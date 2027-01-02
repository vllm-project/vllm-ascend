# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model- and checkpoint-supplied MX quantization scale policy types.

Keep this module free of ``torch_npu`` and model-layer imports so model
classes, worker patches, quantization configs, and CPU unit tests can share
the policy contract without circular or device dependencies.

Resolution scope note: during ``initialize_model``, an active ``ContextVar``
scopes the policy to the exact model class being constructed (isolating target
and draft/MTP models that share a ``quant_config``). Prefer declaring
``mx_quant_scale_policy`` on the model class rather than mutating
``vllm_config.model_config.dynamic_mx_quant_scale_alg`` inside ``__init__``
when a draft model shares the target ``VllmConfig``. Post-init runtime lookups
outside ``initialize_model`` resolve statelessly from the active execution
config (using ``get_active_runtime_mx_policy_config()`` for standalone AR
speculators or ``get_mrv2_draft_routing_config()`` for target-dependent AR
speculators in V2 forward-context construction, and per-layer ``moe_config``
keying for ALLGATHER/MC2 comm implementations).
"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import IntEnum
from functools import wraps
from inspect import signature
from typing import Any

from vllm_ascend.device.hardware_profile import HardwareCapability

logger = logging.getLogger(__name__)


class DynamicMXQuantScaleAlg(IntEnum):
    MAX_EXPONENT = 0
    CEIL = 1
    FP4_CEIL = 2


@dataclass(frozen=True)
class MXQuantScalePolicy:
    """Separate MX quantization scale choices for FP8, FP4, and MC2 paths.

    ``fp8_scale_alg`` selects the ``DynamicMxQuantV3`` scale algorithm for FP8
    weight requantization, explicit norm+quant fusion, and FP8 dynamic
    activation quantization.
    ``fp4_scale_alg`` separately selects the scale algorithm for packed MXFP4
    (``float4_e2m1fn_x2``) activation quantization; when omitted (``None``),
    ``fp8_scale_alg == CEIL`` maps to ``FP4_CEIL`` and other values pass
    through.
    ``mc2_scale_alg`` separately selects the MC2 expert-parallel dispatch and
    combine policy (``CEIL`` switches MC2 dispatch to explicit pre-dispatch
    ``scale_alg=1`` quantization and BF16 combine instead of inline MXFP8
    communication quantization).
    ``required_capability`` optionally gates non-default scale choices behind
    an additional ``HardwareCapability`` (beyond
    ``DYNAMIC_MX_QUANT_SCALE_ALG_ONE``) so model-specific policies only
    activate on verified hardware profiles.
    """

    fp8_scale_alg: DynamicMXQuantScaleAlg = DynamicMXQuantScaleAlg.MAX_EXPONENT
    mc2_scale_alg: DynamicMXQuantScaleAlg = DynamicMXQuantScaleAlg.MAX_EXPONENT
    fp4_scale_alg: DynamicMXQuantScaleAlg | None = None
    required_capability: HardwareCapability | None = None

    def __post_init__(self) -> None:
        fp8_alg = DynamicMXQuantScaleAlg(self.fp8_scale_alg)
        mc2_alg = DynamicMXQuantScaleAlg(self.mc2_scale_alg)
        if self.fp4_scale_alg is None:
            fp4_alg = DynamicMXQuantScaleAlg.FP4_CEIL if fp8_alg == DynamicMXQuantScaleAlg.CEIL else fp8_alg
        else:
            fp4_alg = DynamicMXQuantScaleAlg(self.fp4_scale_alg)
            if fp4_alg == DynamicMXQuantScaleAlg.CEIL:
                fp4_alg = DynamicMXQuantScaleAlg.FP4_CEIL
        if self.required_capability is not None and not isinstance(self.required_capability, HardwareCapability):
            cap_type = type(self.required_capability).__name__
            raise TypeError(f"required_capability must be a HardwareCapability or None, got {cap_type}")
        object.__setattr__(self, "fp8_scale_alg", fp8_alg)
        object.__setattr__(self, "mc2_scale_alg", mc2_alg)
        object.__setattr__(self, "fp4_scale_alg", fp4_alg)


DEFAULT_MX_QUANT_SCALE_POLICY = MXQuantScalePolicy()

# Scoped to the model currently being constructed by ``initialize_model`` so
# target and draft models never leak model-owned defaults across a shared
# ``quant_config`` instance. Stores ``(policy, init_model_config)`` where a
# ``None`` policy still honors direct attributes set on ``init_model_config``
# without falling back to the target model class.
_ACTIVE_INIT_MODEL_STATE: ContextVar[tuple[MXQuantScalePolicy | None, Any] | None] = ContextVar(
    "_vllm_ascend_active_init_mx_quant_scale_policy",
    default=None,
)

# Optional runtime override config (e.g., standalone AR draft execution where
# upstream constructs the forward context with the target VllmConfig).
_ACTIVE_RUNTIME_MX_POLICY_CONFIG: ContextVar[Any] = ContextVar(
    "_vllm_ascend_active_runtime_mx_policy_config",
    default=None,
)


@contextmanager
def mx_quant_scale_policy_context(vllm_config: Any):
    """Scope forward-context MX scale policy resolution to ``vllm_config``."""
    token = _ACTIVE_RUNTIME_MX_POLICY_CONFIG.set(vllm_config)
    try:
        yield
    finally:
        _ACTIVE_RUNTIME_MX_POLICY_CONFIG.reset(token)


def get_active_runtime_mx_policy_config() -> Any:
    return _ACTIVE_RUNTIME_MX_POLICY_CONFIG.get()


def extract_mx_quant_scale_policy(provider: Any) -> MXQuantScalePolicy | None:
    """Return an explicit ``MXQuantScalePolicy`` from a quant config, model
    class, or model config, ignoring unset or mock attributes."""
    if provider is None:
        return None
    policy = getattr(provider, "mx_quant_scale_policy", None)
    if isinstance(policy, MXQuantScalePolicy):
        return policy
    return None


def extract_model_config_scale_alg_policy(model_config: Any) -> MXQuantScalePolicy | None:
    """Convert a model-set ``model_config.dynamic_mx_quant_scale_alg`` integer
    attribute into an equivalent ``MXQuantScalePolicy``."""
    if model_config is None:
        return None
    raw_alg = getattr(model_config, "dynamic_mx_quant_scale_alg", None)
    if isinstance(raw_alg, int) and not isinstance(raw_alg, bool):
        alg = DynamicMXQuantScaleAlg(raw_alg)
        if alg == DynamicMXQuantScaleAlg.FP4_CEIL:
            raise ValueError("model_config.dynamic_mx_quant_scale_alg must be MAX_EXPONENT (0) or CEIL (1), got 2")
        return MXQuantScalePolicy(fp8_scale_alg=alg, mc2_scale_alg=alg)
    return None


def get_active_init_mx_quant_scale_policy() -> MXQuantScalePolicy | None:
    state = _ACTIVE_INIT_MODEL_STATE.get()
    if state is None:
        return None
    policy, init_model_config = state
    direct_policy = extract_mx_quant_scale_policy(init_model_config)
    if direct_policy is not None:
        return direct_policy
    if policy is not None:
        return policy
    legacy_policy = extract_model_config_scale_alg_policy(init_model_config)
    if legacy_policy is not None:
        return legacy_policy
    return DEFAULT_MX_QUANT_SCALE_POLICY


def resolve_model_mx_quant_scale_policy(model_config: Any) -> MXQuantScalePolicy | None:
    """Statelessly resolve a model class's ``mx_quant_scale_policy`` for
    ``model_config`` without mutating ``quant_config`` or ``ModelConfig``."""
    if model_config is None:
        return None
    direct_policy = extract_mx_quant_scale_policy(model_config)
    if direct_policy is not None:
        return direct_policy
    try:
        import vllm.model_executor.model_loader.utils as loader_utils

        model_class, _ = loader_utils.get_model_architecture(model_config)
    except (AttributeError, ImportError, TypeError, ValueError) as exc:
        logger.debug("Skipping model-class MX scale policy lookup for %r: %s", model_config, exc)
        model_class = None
    class_policy = extract_mx_quant_scale_policy(model_class)
    if class_policy is not None:
        return class_policy
    return extract_model_config_scale_alg_policy(model_config)


_PATCH_MARKER = "_vllm_ascend_mx_quant_policy_patched"
_LOADER_MODULE_PREFIXES = (
    "vllm.model_executor.model_loader.",
    "vllm_ascend.model_loader.",
)


def patch_initialize_model_mx_quant_policy() -> None:
    """Wrap vLLM's ``initialize_model`` so each loaded model class's
    ``mx_quant_scale_policy`` is scoped to its own construction without
    mutating shared ``quant_config`` or ``ModelConfig`` objects."""
    import vllm.model_executor.model_loader.base_loader as base_loader
    import vllm.model_executor.model_loader.utils as loader_utils

    original = loader_utils.initialize_model
    if getattr(original, _PATCH_MARKER, False):
        return

    init_signature = signature(original)

    @wraps(original)
    def _initialize_model(*args, **kwargs):
        bound = init_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        vllm_config = bound.arguments["vllm_config"]
        model_config = bound.arguments.get("model_config") or getattr(vllm_config, "model_config", None)
        model_class = bound.arguments.get("model_class")

        if getattr(vllm_config, "quant_config", None) is None:
            active_state: tuple[MXQuantScalePolicy | None, Any] = (DEFAULT_MX_QUANT_SCALE_POLICY, None)
        else:
            if model_class is None and model_config is not None:
                model_class, _ = loader_utils.get_model_architecture(model_config)
            model_policy = extract_mx_quant_scale_policy(model_class)
            active_state = (model_policy, model_config)

        token = _ACTIVE_INIT_MODEL_STATE.set(active_state)
        try:
            return original(*args, **kwargs)
        finally:
            _ACTIVE_INIT_MODEL_STATE.reset(token)

    setattr(_initialize_model, _PATCH_MARKER, True)
    loader_utils.initialize_model = _initialize_model
    if getattr(base_loader, "initialize_model", None) is original:
        base_loader.initialize_model = _initialize_model
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.startswith(_LOADER_MODULE_PREFIXES) and getattr(mod, "initialize_model", None) is original:
            mod.initialize_model = _initialize_model
