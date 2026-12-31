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

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.lora.fused_moe import (
    _is_a3_triton_moe_lora_ready,
    _recover_moe_lora_routing_all2all,
    _recover_moe_lora_routing_allgather,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    reset_lora_indices,
)
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

QuantMoELoRAApply: TypeAlias = Callable[["MoEMlpComputeInput", Any], tuple[torch.Tensor, "torch.npu.Event | None"]]
QuantMoELoRAActivationValidator: TypeAlias = Callable[[torch.Tensor, torch.Tensor | None], None]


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


def _validate_dynamic_int8_activations(
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None,
) -> None:
    if dynamic_scale is not None or hidden_states.dtype == torch.int8:
        raise NotImplementedError("Dynamic INT8 MoE LoRA requires unquantized activations before expert routing.")


def _can_use_active_row_group_list(
    tensor: torch.Tensor,
    group_list: object,
    group_list_type: int,
) -> bool:
    """Return True when Atlas A3 active-row metadata tail-clear can read ``group_list`` safely."""
    return (
        _is_a3_triton_moe_lora_ready(tensor)
        and tensor.ndim == 2
        and tensor.dtype in (torch.bfloat16, torch.float16)
        and tensor.is_contiguous()
        and tensor.shape[1] > 0
        and isinstance(group_list, torch.Tensor)
        and group_list.ndim == 1
        and group_list.is_contiguous()
        and group_list.device == tensor.device
        and group_list.dtype in (torch.int32, torch.int64)
        and group_list_type in (0, 1)
        and 0 < group_list.numel() <= 512
    )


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
    if lora_context is not None and hasattr(lora_context, "precomputed_moe_lora_indices"):
        lora_context.precomputed_moe_lora_indices = None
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
    group_list = mlp_compute_input.group_list
    group_list_type = mlp_compute_input.group_list_type
    use_active_triton_ops = comm_type == MoECommType.ALLGATHER and _can_use_active_row_group_list(
        hidden_states, group_list, group_list_type
    )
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
            group_list=group_list,
            group_list_type=group_list_type,
            output_dtype=input_dtype,
        )[0]

    try:
        if comm_type == MoECommType.ALLGATHER:
            if use_active_triton_ops:
                lora_routing = _recover_moe_lora_routing_allgather(
                    lora_context,
                    mlp_compute_input.expanded_row_idx,
                    mlp_compute_input.topk_ids,
                    group_list=group_list,
                    group_list_type=group_list_type,
                )
            else:
                lora_routing = _recover_moe_lora_routing_allgather(
                    lora_context,
                    mlp_compute_input.expanded_row_idx,
                    mlp_compute_input.topk_ids,
                )
        else:
            lora_routing = _recover_moe_lora_routing_all2all(
                lora_context,
                group_list=group_list,
            )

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
                group_list=group_list,
                group_list_type=group_list_type,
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
    except Exception:
        if lora_context is not None:
            reset_lora_indices(lora_context)
        raise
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
