"""Resolve how AscendStore reacts to a failed KV-pool write.

The policy is read once per process, when the pool worker and the pool
scheduler are created, so both ends agree on whether a failed PUT degrades the
connector to HBM-only or keeps the legacy fail-fast behaviour.

Precedence (highest first):

1. ``store_failure_policy`` in ``kv_connector_extra_config``.
2. The process environment variable ``VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE``.
3. ``vllm.envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE`` when the running vLLM
   registers it.
4. The ``hbm_only`` default.

The process environment is read first because an image may ship an older vLLM
whose ``envs`` module does not declare the variable; in that case only the
environment can select ``preserve``. A blank value counts as unset: both vLLM
and vLLM-Ascend may export the variable as a placeholder in one deployment and
an empty string must not block startup.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import vllm.envs as envs
from vllm.logger import logger

from vllm_ascend import envs as ascend_envs

GRACEFUL_DEGRADE_ENV_VAR = "VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE"
_ENV_TRUE_VALUES = frozenset({"1", "true"})
_ENV_FALSE_VALUES = frozenset({"0", "false"})

_POLICY_PRESERVE = "preserve"
_POLICY_HBM_ONLY = "hbm_only"


def _policy_from_process_env() -> tuple[str, str] | None:
    """Return ``(policy, source)`` from the process environment, if set."""
    raw = ascend_envs.VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE
    if raw is not None and raw.strip():
        value = raw.strip().lower()
        if value in _ENV_FALSE_VALUES:
            return _POLICY_PRESERVE, "env"
        if value in _ENV_TRUE_VALUES:
            return _POLICY_HBM_ONLY, "env"
        raise ValueError(f"{GRACEFUL_DEGRADE_ENV_VAR}={raw!r} is invalid; expected one of 0/1/false/true")
    # An older vLLM may still expose the flag through ``vllm.envs`` (for
    # example when the two repositories are installed side by side).
    value = getattr(envs, GRACEFUL_DEGRADE_ENV_VAR, None)
    if value is not None:
        return (_POLICY_HBM_ONLY if value else _POLICY_PRESERVE), "vllm_envs"
    return None


def resolve_store_failure_policy(
    extra_config: Mapping[str, Any],
    *,
    use_layerwise: bool,
    tp_mismatch: bool,
) -> bool:
    """Whether a failed AscendStore write degrades to HBM-only.

    The fallback only changes how a failed *write* (PUT) is handled, and that
    path does not depend on how loads are issued: a failed load already has its
    own request-level recovery (the backend returns ``None``/error codes
    instead of raising, the worker records failed requests or invalid blocks,
    and the scheduler recomputes or fails the request according to
    ``kv_load_failure_policy``). Sync loads (``load_async=False``, the Ascend
    default) are therefore supported; the old guard that fell back to
    ``preserve`` for them left the shipped default configuration without any
    degradation.

    Layerwise and TP-mismatch modes do not implement the store fallback yet, so
    an explicit ``hbm_only`` request fails fast at startup and a defaulted one
    keeps ``preserve`` semantics with a warning that says why.

    The effective policy and its source are logged, because that INFO line is
    the only reliable way for an operator to tell which behaviour is armed.
    """
    explicit = extra_config.get("store_failure_policy")
    if explicit is not None:
        if explicit not in (_POLICY_PRESERVE, _POLICY_HBM_ONLY):
            raise ValueError("store_failure_policy must be preserve or hbm_only")
        policy, source = explicit, "extra_config"
    else:
        resolved = _policy_from_process_env()
        if resolved is None:
            policy, source = _POLICY_HBM_ONLY, "default"
        else:
            policy, source = resolved

    hbm_on_failure = policy == _POLICY_HBM_ONLY
    fallback_reason = ""
    if hbm_on_failure and (use_layerwise or tp_mismatch):
        reasons = [name for name, active in (("layerwise", use_layerwise), ("tp_mismatch", tp_mismatch)) if active]
        if source == "extra_config":
            raise ValueError("store_failure_policy=hbm_only requires non-layerwise loads and matched TP")
        fallback_reason = f", fell back from hbm_only: {'+'.join(reasons)}"
        logger.warning(
            "store_failure_policy defaults to hbm_only, but layerwise or "
            "TP-mismatch modes do not implement the HBM fallback; keeping "
            "preserve semantics for this instance "
            "(set store_failure_policy explicitly to silence this)"
        )
        hbm_on_failure = False

    logger.info(
        "store_failure_policy=%s (source=%s%s)",
        _POLICY_HBM_ONLY if hbm_on_failure else _POLICY_PRESERVE,
        source,
        fallback_reason,
    )
    return hbm_on_failure
