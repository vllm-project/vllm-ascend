# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# This file is a part of the vllm-ascend project.


from contextlib import suppress

import torch
import torch_npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.activation import AscendSwigluOAIAndMul, AscendSwigluStepAndMul
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput


def maybe_record_event() -> torch.npu.Event | None:
    """Record an NPU event on the current stream for the shared-expert overlap.

    Host-side record_event is expensive, and the events are consumed only by
    the shared-expert side stream, which exists solely when multistream overlap
    is enabled (the wait sites in shared_experts.py gate on the same flag);
    skip the record only when the initialized config proves the overlap is off.
    An uninitialized config cannot prove that, so it keeps the legacy
    always-record behavior instead of changing what the caller sees.
    """
    try:
        overlap = get_ascend_config().multistream_overlap_shared_expert
    except RuntimeError:
        # Ascend config not initialized yet (e.g. unit-test or early-tracing
        # contexts): fall back to the unconditional record.
        return torch.npu.current_stream().record_event()
    if overlap:
        return torch.npu.current_stream().record_event()
    return None


def apply_moe_mlp(
    mlp_compute_input: MoEMlpComputeInput,
    quant_method,
) -> tuple[torch.Tensor, torch.npu.Event | None]:
    """
    Unified MoE MLP entry.
    Quant path is dispatched by each FusedMoEMethod with explicit typed kernel flags.
    """

    supports_fused_mlp = getattr(quant_method, "supports_fused_mlp", None)
    if callable(supports_fused_mlp) and supports_fused_mlp(mlp_compute_input.activation) is True:
        # Fused expert MLPs execute gate/up, activation, and down as one op, so
        # there is no pre-down milestone event to overlap shared-expert work.
        return quant_method.apply_fused_mlp(mlp_compute_input), None

    # When LoRA adapter is used in quantized weight, use individual lora impl.
    use_unfused_for_lora = False
    lora_context = mlp_compute_input.lora_context
    if mlp_compute_input.quant.is_quant and lora_context is not None:
        from vllm_ascend.lora.fused_moe import (
            has_lora,
            reset_lora_indices,
            should_use_unfused_quant_moe_for_lora,
        )

        if has_lora(lora_context):
            from vllm_ascend.lora.quant_moe import quant_apply_mlp_with_moe_lora

            return quant_apply_mlp_with_moe_lora(
                mlp_compute_input=mlp_compute_input,
                quant_method=quant_method,
            )
        use_unfused_for_lora = should_use_unfused_quant_moe_for_lora(
            lora_context,
            mlp_compute_input.quant.quant_type,
        )

    try:
        if use_unfused_for_lora and mlp_compute_input.hidden_states.shape[0] == 0:
            from vllm_ascend.lora.quant_moe import empty_quant_moe_lora_output

            return empty_quant_moe_lora_output(mlp_compute_input, quant_method), maybe_record_event()

        if not use_unfused_for_lora and quant_method.supports_fused_activation(mlp_compute_input.activation):
            hidden_states, act_out_scale = quant_method.apply_gmm1_act_quant(mlp_compute_input)
        else:
            hidden_states = quant_method.apply_gmm1(mlp_compute_input)
            hidden_states = _unified_apply_activation(mlp_compute_input, hidden_states, quant_method)
            hidden_states, act_out_scale = quant_method.apply_act_quant(mlp_compute_input, hidden_states)

        before_gmm2_evt = maybe_record_event()
        hidden_states = quant_method.apply_gmm2(mlp_compute_input, hidden_states, act_out_scale)
        return hidden_states, before_gmm2_evt
    finally:
        if mlp_compute_input.quant.is_quant and lora_context is not None:
            reset_lora_indices(lora_context)


def _unified_apply_activation(
    mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor, quant_method
) -> torch.Tensor:
    activation = mlp_compute_input.activation

    if activation == MoEActivation.SITU:
        hidden_states = _apply_situ(
            hidden_states,
            beta=1.0 if mlp_compute_input.activation_situ_beta is None else mlp_compute_input.activation_situ_beta,
            linear_beta=mlp_compute_input.activation_situ_linear_beta,
        )
    elif activation == MoEActivation.SWIGLUOAI:
        if quant_method is not None and mlp_compute_input.layer is not None:
            with suppress(NotImplementedError):
                weights = quant_method.get_mlp_weights(mlp_compute_input.layer)
                if isinstance(weights, tuple):
                    w1, _ = weights
                    _, _, hidden_size = w1.shape
                    hidden_states = hidden_states.view(-1, hidden_size)
        hidden_states = AscendSwigluOAIAndMul.swiglu_oai_forward(hidden_states)
    elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        hidden_states = DeviceOperator.clipped_swiglu(
            hidden_states,
            swiglu_limit=mlp_compute_input.swiglu_limit,
            swiglu_alpha=mlp_compute_input.swiglu_alpha,
            swiglu_beta=mlp_compute_input.swiglu_beta,
        )
    elif activation == MoEActivation.SWIGLUSTEP:
        hidden_states = AscendSwigluStepAndMul.swiglustep_forward(
            hidden_states, limit=mlp_compute_input.swiglustep_limit
        )
    elif activation == MoEActivation.GELU:
        gate, up = hidden_states.chunk(2, dim=-1)
        hidden_states = torch.nn.functional.gelu(gate) * up
    elif activation == MoEActivation.GELU_TANH:
        gate, up = hidden_states.chunk(2, dim=-1)
        hidden_states = torch.nn.functional.gelu(gate, approximate="tanh") * up
    elif activation == MoEActivation.RELU2_NO_MUL:
        hidden_states = hidden_states.relu().square_()
    else:
        if mlp_compute_input.swiglu_limit > 0:
            gate, up = hidden_states.chunk(2, dim=-1)
            gate.clamp_(max=mlp_compute_input.swiglu_limit)
            up.clamp_(min=-mlp_compute_input.swiglu_limit, max=mlp_compute_input.swiglu_limit)
        hidden_states = torch_npu.npu_swiglu(hidden_states)

    return hidden_states


def _apply_situ(
    hidden_states: torch.Tensor,
    *,
    beta: float,
    linear_beta: float | None,
) -> torch.Tensor:
    """Match SituAndMul.forward_native without constructing a CustomOp in forward."""
    gate, up = hidden_states.chunk(2, dim=-1)
    gate = gate.float()
    up = up.float()
    gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (gate * up).to(hidden_states.dtype)
