# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Extensible quantized MoE LoRA execution for Ascend.

Each quantization scheme registers the dispatch policy and MLP implementation
needed to preserve floating-point LoRA boundaries around quantized base expert
matmuls. The token dispatcher and the common MoE MLP entry therefore do not
need scheme-specific dtype checks.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.lora.fused_moe import (
    _recover_moe_lora_routing_all2all,
    _recover_moe_lora_routing_allgather,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    reset_lora_indices,
)
from vllm_ascend.lora.lora_ops import bgmv_expand_slice, bgmv_shrink
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

QuantMoELoRAApply: TypeAlias = Callable[["MoEMlpComputeInput", Any], tuple[torch.Tensor, "torch.npu.Event | None"]]
QuantMoELoRAActivationValidator: TypeAlias = Callable[[torch.Tensor, torch.Tensor | None], None]

_FUSED_W13_TRITON_RANKS = (1, 2, 4, 8, 16)
_FUSED_W13_MAX_INTER_SIZE = 2048
_FUSED_W13_MAX_INTER_RANK_ELEMS = 16384
_FUSED_W13_MAX_EST_TOKENS = 160
_FUSED_W13_MAX_LOCAL_EXPERTS = 512


@dataclass(frozen=True)
class QuantMoELoRAImpl:
    apply: QuantMoELoRAApply
    validate_activation_input: QuantMoELoRAActivationValidator | None


_QUANT_MOE_LORA_IMPLS: dict[QuantType, QuantMoELoRAImpl] = {}


def register_quant_moe_lora_impl(
    quant_type: QuantType,
    *,
    validate_activation_input: QuantMoELoRAActivationValidator | None = None,
):
    """Register one quantized MoE LoRA implementation."""

    def decorator(apply: QuantMoELoRAApply) -> QuantMoELoRAApply:
        if quant_type in _QUANT_MOE_LORA_IMPLS:
            raise ValueError(f"Quantized MoE LoRA implementation already registered for {quant_type}.")
        _QUANT_MOE_LORA_IMPLS[quant_type] = QuantMoELoRAImpl(
            apply=apply,
            validate_activation_input=validate_activation_input,
        )
        return apply

    return decorator


def has_quant_moe_lora_impl(quant_type: QuantType) -> bool:
    """Return whether ``quant_type`` has a registered quantized MoE LoRA backend."""
    return quant_type in _QUANT_MOE_LORA_IMPLS


def _get_quant_moe_lora_impl(quant_type: QuantType) -> QuantMoELoRAImpl:
    impl = _QUANT_MOE_LORA_IMPLS.get(quant_type)
    if impl is None:
        supported = ", ".join(item.name for item in _QUANT_MOE_LORA_IMPLS)
        raise NotImplementedError(
            "Ascend quantized MoE LoRA has no implementation registered for "
            f"{quant_type.name}. Registered quant types: {supported or 'none'}."
        )
    return impl


def quant_moe_output_dtype(mlp_compute_input: MoEMlpComputeInput, quant_method, *, weights=None) -> torch.dtype:
    """Resolve the unified floating-point output dtype across all EP ranks."""
    if getattr(getattr(mlp_compute_input, "quant", None), "quant_type", None) == QuantType.W4A8:
        return torch.bfloat16
    if weights is None:
        weights, layer = getattr(mlp_compute_input, "weights", None), getattr(mlp_compute_input, "layer", None)
        get_w = getattr(quant_method, "get_mlp_weights", None) if (quant_method and layer is not None) else None
        if callable(get_w):
            with suppress(NotImplementedError):
                weights = get_w(layer)
    w2_scale = getattr(weights, "w2_scale", None)
    scale_t = w2_scale[0] if isinstance(w2_scale, (list, tuple)) and w2_scale else w2_scale
    if isinstance(scale_t, torch.Tensor) and scale_t.is_floating_point():
        return scale_t.dtype
    hs = mlp_compute_input.hidden_states
    return hs.dtype if hs.is_floating_point() else torch.bfloat16


def empty_quant_moe_lora_output(mlp_compute_input: MoEMlpComputeInput, quant_method) -> torch.Tensor:
    """Return an empty MoE output tensor matching the unified EP floating-point dtype."""
    hs = mlp_compute_input.hidden_states
    dt = quant_moe_output_dtype(mlp_compute_input, quant_method)
    return hs if hs.dtype == dt else hs.new_empty(hs.shape, dtype=dt)


def quant_apply_mlp_with_moe_lora(
    *, mlp_compute_input: MoEMlpComputeInput, quant_method=None
) -> tuple[torch.Tensor, torch.npu.Event | None]:
    """Dispatch an active quantized MoE LoRA batch to its backend."""
    return _get_quant_moe_lora_impl(mlp_compute_input.quant.quant_type).apply(mlp_compute_input, quant_method)


def validate_quant_moe_lora_activation_input(
    *,
    quant_type: QuantType,
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None,
) -> None:
    """Validate activations before quantized MoE LoRA prepare/dispatch."""
    impl = _get_quant_moe_lora_impl(quant_type)
    if impl.validate_activation_input is not None:
        impl.validate_activation_input(hidden_states, dynamic_scale)


def _next_pow2(value: int) -> int:
    return 1 << (max(value, 1) - 1).bit_length()


def _is_standard_silu_activation(activation: object) -> bool:
    act_name = getattr(activation, "value", activation)
    return activation in (None, MoEActivation.SILU) or act_name == "silu"


def _has_default_punica_moe_ops(punica_wrapper: object) -> bool:
    """Guard fused paths against unit-test monkeypatches of BGMV hooks."""
    if punica_wrapper is None or getattr(punica_wrapper, "_use_torch_ops", False):
        return False
    cur_shrink = getattr(punica_wrapper, "bgmv_shrink", None)
    cur_expand = getattr(punica_wrapper, "bgmv_expand_slice", None)
    from vllm_ascend.lora import triton_ops

    return cur_shrink in (bgmv_shrink, triton_ops.bgmv_shrink) and cur_expand in (
        bgmv_expand_slice,
        triton_ops.bgmv_expand_slice,
    )


def _ensure_w13_triton_op() -> None:
    if not hasattr(torch.ops.vllm, "moe_lora_w13_fused_swiglu_quant"):
        import vllm_ascend.ops.triton.moe_lora_w13  # noqa: F401


def _is_w13_triton_device_ready(tensor: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and tensor.device.type == "npu"
        and get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3)
    )


def _try_fused_w13_swiglu_quant(
    lora_context: Any,
    hidden_states: torch.Tensor,
    gate_up_out: torch.Tensor,
    lora_routing: tuple[torch.Tensor, torch.Tensor],
    group_list: object,
    group_list_type: int,
    swiglu_limit: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse w13 LoRA shrink+expand + SwiGLU + dynamic INT8 quant into 1 48-AIV Triton launch."""
    if lora_context is None or not _is_w13_triton_device_ready(hidden_states):
        return None
    if bool(getattr(lora_context, "fully_sharded", False)) and getattr(lora_context, "tp_size", 1) > 1:
        return None
    punica_wrapper = getattr(lora_context, "punica_wrapper", None)
    if not _has_default_punica_moe_ops(punica_wrapper):
        return None

    if not (
        hidden_states.ndim == 2
        and gate_up_out.ndim == 2
        and hidden_states.is_contiguous()
        and gate_up_out.is_contiguous()
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and gate_up_out.dtype in (torch.bfloat16, torch.float16)
        and isinstance(group_list, torch.Tensor)
        and group_list.ndim == 1
        and group_list.is_contiguous()
        and group_list.device == gate_up_out.device
        and group_list.dtype in (torch.int32, torch.int64)
        and group_list_type in (0, 1)
        and 0 < group_list.numel() <= _FUSED_W13_MAX_LOCAL_EXPERTS
    ):
        return None

    num_rows, hidden_size = hidden_states.shape
    full_width = gate_up_out.shape[1]
    if num_rows == 0 or gate_up_out.shape[0] != num_rows or (full_width & 1) != 0:
        return None
    inter_size = full_width // 2
    if inter_size <= 0 or inter_size > _FUSED_W13_MAX_INTER_SIZE:
        return None

    # Keep large prefill batches on the native Cube/BGMV path so 48-AIV vector loops never slow TTFT.
    top_k = max(int(getattr(lora_context, "top_k", 1) or 1), 1)
    est_tokens = (num_rows + top_k - 1) // top_k
    if est_tokens > _FUSED_W13_MAX_EST_TOKENS:
        return None

    w13_a = getattr(lora_context, "w13_lora_a_stacked", None)
    w13_b = getattr(lora_context, "w13_lora_b_stacked", None)
    adapter_enabled = getattr(lora_context, "adapter_enabled", None)
    if not (
        isinstance(w13_a, tuple)
        and isinstance(w13_b, tuple)
        and len(w13_a) == len(w13_b)
        and len(w13_a) in (1, 2)
        and isinstance(adapter_enabled, torch.Tensor)
    ):
        return None

    a0_raw = w13_a[0]
    b0_raw = w13_b[0]
    if not (
        isinstance(a0_raw, torch.Tensor)
        and isinstance(b0_raw, torch.Tensor)
        and a0_raw.ndim == 4
        and b0_raw.ndim == 4
        and a0_raw.is_contiguous()
        and b0_raw.is_contiguous()
        and a0_raw.shape[-1] == hidden_size
        and a0_raw.dtype == hidden_states.dtype
        and b0_raw.dtype == gate_up_out.dtype
    ):
        return None

    rank = int(a0_raw.shape[-2])
    if (
        rank not in _FUSED_W13_TRITON_RANKS
        or int(b0_raw.shape[-1]) != rank
        or max(64, _next_pow2(inter_size)) * rank > _FUSED_W13_MAX_INTER_RANK_ELEMS
    ):
        return None

    experts_a = int(a0_raw.shape[1])
    experts_b = int(b0_raw.shape[1])
    if len(w13_a) == 1:
        if int(b0_raw.shape[-2]) != full_width:
            return None
        a0_flat = a0_raw.view(-1, rank, hidden_size)
        a1_flat = a0_flat
        b_full = b0_raw.view(-1, full_width, rank)
        b0_flat = b_full[:, :inter_size, :]
        b1_flat = b_full[:, inter_size:, :]
        shared_a = True
    else:
        a1_raw = w13_a[1]
        b1_raw = w13_b[1]
        if not (
            isinstance(a1_raw, torch.Tensor)
            and isinstance(b1_raw, torch.Tensor)
            and a1_raw.shape == a0_raw.shape
            and b1_raw.shape == b0_raw.shape
            and a1_raw.is_contiguous()
            and b1_raw.is_contiguous()
            and a1_raw.dtype == hidden_states.dtype
            and b1_raw.dtype == gate_up_out.dtype
            and int(b0_raw.shape[-2]) == inter_size
        ):
            return None
        a0_flat = a0_raw.view(-1, rank, hidden_size)
        a1_flat = a1_raw.view(-1, rank, hidden_size)
        b0_flat = b0_raw.view(-1, inter_size, rank)
        b1_flat = b1_raw.view(-1, inter_size, rank)
        shared_a = a0_flat.data_ptr() == a1_flat.data_ptr()

    expert_per_row, lora_per_row = lora_routing
    if expert_per_row.numel() != num_rows or lora_per_row.numel() != num_rows:
        return None

    num_experts = max(experts_a, experts_b)
    shrink_idx: torch.Tensor | None = None
    expand_idx: torch.Tensor | None = None
    precomputed = getattr(lora_context, "precomputed_moe_lora_indices", None)
    if (
        isinstance(precomputed, tuple)
        and len(precomputed) == 4
        and precomputed[3] == num_experts
        and isinstance(precomputed[0], torch.Tensor)
        and precomputed[0].numel() == num_rows
    ):
        per_expert_idx, precomp_shared_idx, _, _ = precomputed
        cand_shrink = precomp_shared_idx if experts_a == 1 else per_expert_idx
        cand_expand = precomp_shared_idx if experts_b == 1 else per_expert_idx
        if (
            isinstance(cand_shrink, torch.Tensor)
            and isinstance(cand_expand, torch.Tensor)
            and cand_shrink.dtype == torch.int64
            and cand_expand.dtype == torch.int64
            and cand_shrink.is_contiguous()
            and cand_expand.is_contiguous()
            and cand_shrink.numel() == num_rows
            and cand_expand.numel() == num_rows
        ):
            shrink_idx = cand_shrink
            expand_idx = cand_expand

    if shrink_idx is None or expand_idx is None:
        expert_idx = expert_per_row.view(-1).to(torch.long)
        lora_map = lora_per_row.view(-1).to(torch.long)
        lora_idx_safe = lora_map.clamp(min=0)
        enabled = (lora_map >= 0) & adapter_enabled[lora_idx_safe].bool()
        combined_idx = torch.where(
            enabled,
            lora_idx_safe * num_experts + expert_idx,
            torch.full_like(lora_map, -1),
        ).contiguous()
        shrink_idx = expand_idx = combined_idx
        if experts_a != experts_b:
            shared_idx = torch.where(enabled, lora_idx_safe, -1).contiguous()
            if experts_a == 1:
                shrink_idx = shared_idx
            else:
                expand_idx = shared_idx

    _ensure_w13_triton_op()
    return torch.ops.vllm.moe_lora_w13_fused_swiglu_quant(
        hidden_states,
        gate_up_out,
        a0_flat,
        a1_flat,
        b0_flat,
        b1_flat,
        shrink_idx,
        expand_idx,
        group_list,
        int(group_list_type),
        float(swiglu_limit),
        shared_a,
    )


def _validate_dynamic_int8_activations(
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None,
) -> None:
    if dynamic_scale is not None or hidden_states.dtype == torch.int8:
        raise NotImplementedError("Dynamic INT8 MoE LoRA requires unquantized activations before expert routing.")


@register_quant_moe_lora_impl(QuantType.W4A8, validate_activation_input=_validate_dynamic_int8_activations)
@register_quant_moe_lora_impl(QuantType.W8A8, validate_activation_input=_validate_dynamic_int8_activations)
def _apply_dynamic_int8_moe_lora(
    mlp_compute_input: MoEMlpComputeInput,
    quant_method=None,
) -> tuple[torch.Tensor, torch.npu.Event | None]:
    """Run INT8/INT4 base experts with dynamic INT8 activations and BF16/FP16 LoRA boundaries."""
    is_w4a8 = getattr(getattr(mlp_compute_input, "quant", None), "quant_type", None) == QuantType.W4A8
    comm_type = _EXTRA_CTX.moe_comm_type
    if comm_type not in {MoECommType.ALLGATHER, MoECommType.ALLTOALL}:
        raise NotImplementedError(
            "Ascend quantized MoE LoRA currently supports the AllGather TP and AlltoAll EP paths; "
            "MC2 and FusedMC2 are unsupported."
        )
    lora_context = mlp_compute_input.lora_context
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.parallel_config.enable_eplb:
        raise NotImplementedError("Ascend quantized MoE LoRA does not support EPLB.")

    hidden_states = mlp_compute_input.hidden_states
    if mlp_compute_input.dynamic_scale is not None or hidden_states.dtype == torch.int8:
        raise AssertionError(
            "Quantized MoE LoRA requires BF16/FP16 routed activations. "
            "Dispatch-side quantization must be disabled for LoRA batches."
        )
    if comm_type == MoECommType.ALLGATHER and (
        mlp_compute_input.expanded_row_idx is None or mlp_compute_input.topk_ids is None
    ):
        raise AssertionError("Quantized MoE LoRA requires AllGather routing metadata (expanded_row_idx and topk_ids).")
    if hidden_states.shape[0] == 0:
        from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event

        if lora_context is not None:
            reset_lora_indices(lora_context)
        return empty_quant_moe_lora_output(mlp_compute_input, quant_method), maybe_record_event()

    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.fused_moe.moe_mlp import _unified_apply_activation, maybe_record_event

    weights = None
    input_dtype = hidden_states.dtype
    w2: list[Any] = []
    w2_scale: list[Any] = []
    if is_w4a8:
        if quant_method is None or mlp_compute_input.layer is None:
            raise AssertionError("W4A8 MoE LoRA requires both quant_method and the routed-expert layer.")
        gate_up_out = quant_method.apply_gmm1(mlp_compute_input)
    else:
        weights = (
            quant_method.get_mlp_weights(mlp_compute_input.layer)
            if quant_method is not None and mlp_compute_input.layer is not None
            else mlp_compute_input.weights
        )
        if isinstance(weights, tuple):
            raise NotImplementedError("Quantized MoE LoRA does not support tuple MLP weights.")
        if weights.w1_scale_bias is not None or weights.w2_scale_bias is not None:
            raise NotImplementedError("Quantized MoE LoRA does not support fused scale-bias.")
        if weights.w1_offset is not None or weights.w2_offset is not None:
            raise NotImplementedError("Quantized MoE LoRA does not support antiquant offsets.")

        w1 = weights.w1 if isinstance(weights.w1, list) else [weights.w1]
        w2 = weights.w2 if isinstance(weights.w2, list) else [weights.w2]
        w1_scale = weights.w1_scale if isinstance(weights.w1_scale, list) else [weights.w1_scale]
        w2_scale = weights.w2_scale if isinstance(weights.w2_scale, list) else [weights.w2_scale]
        if not all(len(values) == 1 for values in (w1, w2, w1_scale, w2_scale)):
            raise NotImplementedError("Quantized MoE LoRA does not support per-expert tensor lists.")
        if w1_scale[0] is None or w2_scale[0] is None:
            raise AssertionError("Quantized MoE LoRA requires w1 and w2 weight scales.")

        quantized_input, input_scale = DeviceOperator.npu_dynamic_quant(
            hidden_states=hidden_states,
            dynamic_scale=None,
            act_quant_type=torch.int8,
            use_mxfp_quant=False,
        )
        w1_scale_t = w1_scale[0].to(w2_scale[0].dtype)
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[quantized_input],
            weight=w1,
            scale=[w1_scale_t],
            per_token_scale=[input_scale],
            split_item=2,
            group_type=0,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            output_dtype=input_dtype,
        )[0]

    if comm_type == MoECommType.ALLGATHER:
        lora_routing = _recover_moe_lora_routing_allgather(
            lora_context,
            mlp_compute_input.expanded_row_idx,
            mlp_compute_input.topk_ids,
        )
    else:
        lora_routing = _recover_moe_lora_routing_all2all(
            lora_context,
            group_list=mlp_compute_input.group_list,
        )
    fused_w13_result = None
    if (
        (not is_w4a8 or getattr(quant_method, "act_quant_type", torch.int8) == torch.int8)
        and mlp_compute_input.topk_scales is None
        and _is_standard_silu_activation(mlp_compute_input.activation)
    ):
        fused_w13_result = _try_fused_w13_swiglu_quant(
            lora_context,
            hidden_states,
            gate_up_out,
            lora_routing,
            mlp_compute_input.group_list,
            int(mlp_compute_input.group_list_type),
            float(mlp_compute_input.swiglu_limit or 0.0),
        )

    if fused_w13_result is not None:
        activated, quantized_activated, activated_scale = fused_w13_result
    else:
        moe_lora_apply_w13(
            lora_context,
            gate_up_out=gate_up_out,
            hidden_states=hidden_states,
            lora_routing=lora_routing,
        )

        activated = _unified_apply_activation(mlp_compute_input, gate_up_out, quant_method)
        if mlp_compute_input.topk_scales is not None:
            activated *= mlp_compute_input.topk_scales

        if is_w4a8:
            quantized_activated, activated_scale = quant_method.apply_act_quant(mlp_compute_input, activated)
        else:
            quantized_activated, activated_scale = DeviceOperator.npu_dynamic_quant(
                hidden_states=activated,
                dynamic_scale=None,
                act_quant_type=torch.int8,
                use_mxfp_quant=False,
            )

    before_gmm2_evt = maybe_record_event()
    if is_w4a8:
        down_out = quant_method.apply_gmm2(mlp_compute_input, quantized_activated, activated_scale)
    else:
        down_out = DeviceOperator.npu_grouped_matmul_gmm2(
            hidden_states=quantized_activated,
            weight=w2,
            weight_scale=w2_scale,
            per_token_scale=activated_scale,
            group_list=mlp_compute_input.group_list,
            group_list_type=mlp_compute_input.group_list_type,
            input_dtype=input_dtype,
            act_quant_type=torch.int8,
            weight_quant_type=None,
            scale_type=None,
            per_token_scale_type=None,
            use_bf16=input_dtype == torch.bfloat16,
            use_mxfp_quant=False,
            bias=None,
            fallback_output_dtype=input_dtype,
            mxfp_quant_dtype=None,
        )
    moe_lora_apply_w2(
        lora_context,
        down_out=down_out,
        silu_out=activated,
        lora_routing=lora_routing,
    )
    out_dtype = quant_moe_output_dtype(mlp_compute_input, quant_method, weights=weights)
    if down_out.dtype != out_dtype:
        down_out = down_out.to(out_dtype)
    return down_out, before_gmm2_evt


__all__ = [
    "has_quant_moe_lora_impl",
    "quant_apply_mlp_with_moe_lora",
    "register_quant_moe_lora_impl",
    "validate_quant_moe_lora_activation_input",
]
