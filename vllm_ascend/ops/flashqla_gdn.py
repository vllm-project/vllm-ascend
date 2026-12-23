# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional FlashQLA-NPU GDN Prefill adapter for vLLM-Ascend.

Default behavior is strictly unchanged: when neither
``additional_config["gdn_prefill_backend"]`` nor
``VLLM_ASCEND_GDN_PREFILL_BACKEND`` selects ``"flashqla"`` or ``"auto"``,
this adapter returns ``None`` immediately without importing ``flashqla``.

All backend eligibility and mutual-exclusion checks (RecoverSSM, PCP, MTP /
speculative decode, prefix-cache checkpoint prefill, unsplit mixed
decode-prefill, dtype/device/graph capture) run *before* ``causal_conv1d_fn``
so ``conv_state`` and ``ssm_state`` are mutated at most once per step and
``causal_conv1d_fn`` emits flat BSND (``head_num=0``) only when FlashQLA is
guaranteed to execute.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from vllm.logger import logger

import vllm_ascend.envs as envs

_LOGGED_FLASHQLA_ACTIVE = False
_SUPPORTED_MODES = ("fla", "flashqla", "auto")


@lru_cache(maxsize=1)
def _import_flashqla():
    try:
        import flashqla

        return flashqla
    except Exception as exc:
        logger.warning_once(
            "FlashQLA-NPU backend requested but `flashqla` package could not be "
            "imported (%s); falling back to FLA-NPU.",
            exc,
        )
        return None


def _normalize_mode(raw: Any, *, source: str, allow_auto_opt_in: bool = True) -> str:
    if raw is None:
        return "fla"
    mode = str(raw).strip().lower()
    if mode in ("", "default", "triton", "fla"):
        return "fla"
    if mode == "flashqla":
        return "flashqla"
    if mode == "flashqla_auto":
        return "auto"
    if mode == "auto":
        # Preserve backward compatibility for additional_config["gdn_prefill_backend"]="auto"
        # unless explicitly enabled via flashqla_auto or VLLM_ASCEND_GDN_PREFILL_BACKEND=auto.
        return "auto" if allow_auto_opt_in else "fla"
    logger.warning_once(
        "Unsupported GDN prefill backend %r from %s; supported values are "
        "'fla', 'triton', 'flashqla', 'flashqla_auto', and 'auto'. Falling back to 'fla'.",
        raw,
        source,
    )
    return "fla"


def _get_initialized_ascend_config() -> Any | None:
    try:
        from vllm_ascend.ascend_config import _ASCEND_CONFIG

        return _ASCEND_CONFIG
    except Exception:
        return None


def get_gdn_prefill_backend_mode(ascend_config: Any | None = None) -> str:
    """Resolve effective GDN prefill backend mode: ``fla`` (default), ``flashqla``, or ``auto``.

    Precedence:
      1. ``ascend_config.gdn_prefill_backend`` (from ``additional_config``) when explicitly set.
      2. ``VLLM_ASCEND_GDN_PREFILL_BACKEND`` environment variable.
      3. Default ``"fla"``.
    """
    cfg = ascend_config if ascend_config is not None else _get_initialized_ascend_config()
    cfg_val = getattr(cfg, "gdn_prefill_backend", None) if cfg is not None else None
    if cfg_val is not None:
        return _normalize_mode(
            cfg_val,
            source="additional_config.gdn_prefill_backend",
            allow_auto_opt_in=False,
        )
    return _normalize_mode(
        envs.VLLM_ASCEND_GDN_PREFILL_BACKEND,
        source="VLLM_ASCEND_GDN_PREFILL_BACKEND",
    )


def plan_flashqla_prefill(
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    total_tokens: int,
    prebuilt_meta: Any,
    dtype: torch.dtype,
    device_type: str,
    can_use_bnsd_conv: bool,
    has_spec_decode: bool = False,
    use_recoverssm: bool = False,
    use_checkpoint_prefill: bool = False,
    pcp_world_size: int = 1,
    mixed_decode_prefill_unsplit: bool = False,
    ascend_config: Any | None = None,
) -> Any | None:
    """Plan FlashQLA vs FLA-NPU before ``causal_conv1d_fn``.

    Returns a ``flashqla.DispatchDecision`` if FlashQLA should execute this
    prefill step (zero-copy packed BSND), or ``None`` to retain the untouched
    upstream FLA-NPU / fallback path.
    """
    mode = get_gdn_prefill_backend_mode(ascend_config=ascend_config)
    if mode == "fla":
        return None

    # Explicit mutual exclusion with features that own conv/state layout or
    # chunk recurrence semantics (checked prior to any state mutation).
    if (
        total_tokens <= 0
        or prebuilt_meta is None
        or dtype != torch.bfloat16
        or device_type != "npu"
        or has_spec_decode
        or use_recoverssm
        or use_checkpoint_prefill
        or pcp_world_size > 1
        or mixed_decode_prefill_unsplit
    ):
        return None

    fq = _import_flashqla()
    if fq is None:
        return None

    # Restrict to verified Atlas A3 (Ascend910_9382); explicitly reject Ascend910B / A2 / 950 / 310P.
    get_soc = getattr(fq, "get_npu_device_name", None)
    if callable(get_soc):
        soc_name = get_soc()
        if not soc_name or not str(soc_name).startswith("Ascend910_9382"):
            return None
    soc_check = getattr(fq, "is_supported_ascend_soc", None)
    if callable(soc_check) and not soc_check():
        return None

    cu_host = (
        prebuilt_meta.cu_seqlens_kern
        if getattr(prebuilt_meta, "keep_meta", None) is not None
        else getattr(prebuilt_meta, "cu_seqlens_host", None)
    )
    num_seqs = max(0, len(cu_host) - 1) if cu_host is not None else 1

    decision = fq.select_gdn_backend(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        total_tokens=total_tokens,
        num_seqs=num_seqs,
        dtype=dtype,
        device_type=device_type,
        mode=mode,
        input_layout="BNSD" if can_use_bnsd_conv else "BSND",
        has_prepared_meta=(cu_host is not None),
        can_use_bnsd_conv=can_use_bnsd_conv,
        allow_graph_capture=False,
        enable_wy_cp=False,
    )
    if decision.backend != "flashqla":
        return None
    return decision


def flashqla_gdn_prefill_packed(
    *,
    mixed_qkv: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float,
    prebuilt_meta: Any,
    decision: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute FlashQLA-NPU prefill directly on native flat ``mixed_qkv`` (zero copy)."""
    fq = _import_flashqla()
    assert fq is not None
    global _LOGGED_FLASHQLA_ACTIVE
    if not _LOGGED_FLASHQLA_ACTIVE:
        _LOGGED_FLASHQLA_ACTIVE = True
        logger.info(
            "FlashQLA-NPU GDN prefill active (packed zero-copy, reason=%s, mixed_qkv=%s stride=%s, Hk=%d, Hv=%d).",
            getattr(decision, "reason", "flashqla"),
            tuple(mixed_qkv.shape),
            tuple(mixed_qkv.stride()),
            num_k_heads,
            num_v_heads,
        )
    return fq.execute_flashqla_prefill_packed(
        mixed_qkv,
        g,
        beta,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        scale=scale,
        initial_state=initial_state,
        cu_seqlens_host=prebuilt_meta.cu_seqlens_host,
        keep_meta=prebuilt_meta.keep_meta,
        cu_seqlens_kern=prebuilt_meta.cu_seqlens_kern,
        use_qk_l2norm=True,
        state_v_first=True,
        step_owner=prebuilt_meta,
        use_wy_cp=False,
        require_zero_copy=True,
    )
