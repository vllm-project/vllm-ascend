# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek Sparse Attention (DSA / V4.1) LoRA runtime and load-time helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from vllm.lora.layers.base import BaseLayerWithLoRA

from vllm_ascend.utils import oproj_tp_enable

_DSA_PROJECTION_NAMES: tuple[str, ...] = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
_DSA_QKV_CV_ATTRS: tuple[tuple[str, str], ...] = (("wq_a", "cv_wq_a"), ("wkv", "cv_wkv"), ("wq_b", "cv_wq_b"))


def is_lora_wrapped(linear: Any) -> bool:
    """Return whether ``linear`` is wrapped by LoRA and must not bypass ``forward``."""
    return isinstance(linear, BaseLayerWithLoRA)


def is_npu_stream_capturing() -> bool:
    """Return True only when an NPU stream is genuinely capturing an ACLGraph."""
    npu = getattr(torch, "npu", None)
    fn = getattr(npu, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    return fn() is True


def layer_has_active_lora_delta(layer: Any, *, default_without_punica: bool = False) -> bool:
    """Return whether a LoRA-wrapped layer owes a delta for the current batch."""
    if not is_lora_wrapped(layer):
        return False
    pw = getattr(layer, "punica_wrapper", None)
    if pw is None:
        return default_without_punica
    return not getattr(pw, "no_lora", False)


def layer_needs_lora_path(layer: Any) -> bool:
    """Return whether a wrapped layer must stay on the LoRA path for this step."""
    if not is_lora_wrapped(layer):
        return False
    if is_npu_stream_capturing():
        return True
    return layer_has_active_lora_delta(layer, default_without_punica=True)


def apply_dsa_wo_a_lora_delta(
    wo_a: Any, o_proj_input: torch.Tensor, output: torch.Tensor, *, n_local_groups: int
) -> torch.Tensor:
    """Apply the LoRA delta bypassed by the grouped ``wo_a`` matmul."""
    if not layer_has_active_lora_delta(wo_a):
        return output
    from vllm.lora.layers import ColumnParallelLinearWithShardedLoRA

    if isinstance(wo_a, ColumnParallelLinearWithShardedLoRA):
        raise NotImplementedError("LoRA on wo_a does not support --fully-sharded-loras. Disable it or drop wo_a.")
    if oproj_tp_enable() or n_local_groups != 1:
        raise NotImplementedError(
            "LoRA on wo_a requires a single local o_proj group per rank "
            f"(got n_local_groups={n_local_groups}, fine-grained o_proj TP={oproj_tp_enable()}). "
            "Use TP equal to o_groups, or drop wo_a from the adapter."
        )
    n = output.shape[0]
    return wo_a._apply_lora_to_output(o_proj_input.reshape(n, -1), output.reshape(n, -1)).view_as(output)


def project_dsa_wo_a_with_lora(impl: Any, o_proj_input: torch.Tensor) -> torch.Tensor:
    """Project a LoRA-wrapped ``wo_a`` layer while preserving the 3D grouped layout."""
    from vllm_ascend.lora.custom_layer import AscendDeepseekV4GroupedWoAWithLoRA

    wo_a = impl.wo_a
    if isinstance(wo_a, AscendDeepseekV4GroupedWoAWithLoRA):
        return wo_a(o_proj_input)
    from vllm_ascend.models.deepseek_v4.grouped_wo_a import grouped_wo_a_projection

    output = grouped_wo_a_projection(
        o_proj_input,
        wo_a.weight,
        getattr(wo_a, "weight_scale", None),
        impl.n_local_groups,
        impl.support_fp8_attention,
    )
    return apply_dsa_wo_a_lora_delta(wo_a, o_proj_input, output, n_local_groups=impl.n_local_groups)


def assert_dsa_wo_b_oproj_tp_supported(wo_b: Any) -> None:
    if is_lora_wrapped(wo_b):
        raise NotImplementedError("LoRA on wo_b does not support fine-grained o_proj TP. Disable it or drop wo_b.")


def dsa_prolog_uses_lora(attn_or_impl: Any) -> bool:
    """True when Q/KV or indexer prolog projections are wrapped with LoRA."""
    idx = getattr(attn_or_impl, "indexer", None)
    return any(is_lora_wrapped(getattr(attn_or_impl, a, None)) for a in ("wq_a", "wq_b", "wkv")) or any(
        is_lora_wrapped(getattr(idx, a, None)) for a in ("wq_b", "weights_proj")
    )


def dsa_prolog_has_active_lora(attn_or_impl: Any) -> bool:
    """True when Q/KV or indexer prolog projections need LoRA execution on this step."""
    if is_npu_stream_capturing():
        return dsa_prolog_uses_lora(attn_or_impl)
    idx = getattr(attn_or_impl, "indexer", None)
    return any(
        layer_has_active_lora_delta(getattr(attn_or_impl, a, None), default_without_punica=True)
        for a in ("wq_a", "wq_b", "wkv")
    ) or any(
        layer_has_active_lora_delta(getattr(idx, a, None), default_without_punica=True)
        for a in ("wq_b", "weights_proj")
    )


def tag_dsa_lora_constraints(model: nn.Module) -> None:
    """Tag DSA ``wo_a``/``wo_b`` layers with topology metadata before LoRA wrapping."""
    if not callable(getattr(model, "modules", None)):
        return
    grouped_wo_a_cls = dsa_attn_cls = None
    for module in model.modules():
        if not (hasattr(module, "dsa_attn") and hasattr(module, "n_local_groups")):
            continue
        if dsa_attn_cls is None:
            from vllm_ascend.models.deepseek_v4.grouped_wo_a import AscendDeepseekV4GroupedWoA
            from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention

            dsa_attn_cls, grouped_wo_a_cls = AscendDeepseekSparseAttention, AscendDeepseekV4GroupedWoA
        if not isinstance(module, dsa_attn_cls):
            continue
        wo_a, wo_b = getattr(module, "wo_a", None), getattr(module, "wo_b", None)
        is_v4_grouped = wo_a is not None and grouped_wo_a_cls is not None and isinstance(wo_a, grouped_wo_a_cls)
        if wo_a is not None and not is_v4_grouped:
            wo_a._ascend_dsa_n_local_groups = module.n_local_groups
        if wo_b is not None:
            wo_b._ascend_dsa_wo_b = True
            if not is_v4_grouped:
                wo_b._ascend_dsa_wo_b_n_local_groups = module.n_local_groups


def rebind_dsa_projection_module(
    module: nn.Module,
    base_to_wrapped: dict[int, BaseLayerWithLoRA],
) -> None:
    """Re-bind one DSA attention module and its impl projection caches after LoRA wrapping."""
    impl = getattr(getattr(module, "dsa_attn", None), "impl", None)
    if impl is None:
        return
    owner_ref = getattr(module, "_output_projection_owner_ref", None)
    owner = owner_ref() if callable(owner_ref) else None
    rebound_qkv = False
    for name in _DSA_PROJECTION_NAMES:
        local, current = getattr(module, name, None), getattr(impl, name, None)
        canonical = getattr(owner, name, None) if owner is not None else None
        resolved = (
            canonical
            if is_lora_wrapped(canonical)
            else base_to_wrapped.get(id(local), base_to_wrapped.get(id(current), local))
        )
        if resolved is not None and resolved is not local:
            setattr(module, name, resolved)
        if resolved is not None and resolved is not current:
            setattr(impl, name, resolved)
            rebound_qkv |= name in ("wq_a", "wq_b", "wkv")
    if getattr(impl, "pcp_q_projection_overlap", False) and dsa_prolog_uses_lora(impl):
        impl.pcp_q_projection_overlap = False
    if rebound_qkv:
        from vllm_ascend.ops.cv_linear import CVLinearWrapper

        for name, cv_attr in _DSA_QKV_CV_ATTRS:
            layer = getattr(impl, name, None)
            if hasattr(layer, "quant_method"):
                setattr(impl, cv_attr, CVLinearWrapper(layer))
