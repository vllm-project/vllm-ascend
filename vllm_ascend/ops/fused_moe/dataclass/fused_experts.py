#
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
#

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.device.hardware_profile import MoERangeMaskThresholds
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams, build_quant_params
from vllm_ascend.ops.fused_moe.dataclass.router_input import MoeRouterInput
from vllm_ascend.quantization.quant_type import QuantType


@dataclass(frozen=True, slots=True)
class MegamoeSharedWeights:
    """Shared-expert weights rebuilt for the A5 MegaMoe operator.

    Produced by ``AscendSharedExperts`` after weight loading and carried by
    ``MegamoeSharedExpertFusion`` on the routed-expert layer; quant methods
    forward it into ``MoEWeights.shared_*`` for the operator call.
    Field names mirror the ``MoEWeights.shared_*`` fields: one tensor per
    shared expert, w1 (2*intermediate, hidden) + scale
    (2*intermediate, k//2, 2), w2 (hidden, intermediate) + scale
    (hidden, k//2, 2).
    """

    w1: list[torch.Tensor]
    w2: list[torch.Tensor]
    w1_scale: list[torch.Tensor]
    w2_scale: list[torch.Tensor]


@dataclass(slots=True)
class MegamoeSharedExpertFusion:
    """Live handle for the shared expert fused into the A5 MegaMoe operator.

    ``AscendSharedExperts.megamoe_shared_fusion()`` returns one instance and
    ``AscendMoERunner`` installs it on the routed-expert layer at
    construction. Weight loading runs after construction, so the fields stay
    ``None`` until both shared linears have been rebuilt for the MegaMoe
    layout; consumers treat ``weights is None`` as "fusion inactive".
    """

    weights: MegamoeSharedWeights | None = None
    quant_out_dtype: int | None = None
    weight_type: int | None = None


@dataclass(frozen=True, slots=True)
class MoEWeights:
    """Dense and quantized weight payloads consumed by MoE execution."""

    w1: torch.Tensor | list[torch.Tensor]
    w2: torch.Tensor | list[torch.Tensor]
    w1_bias: torch.Tensor | None = None
    w2_bias: torch.Tensor | None = None
    w1_scale: torch.Tensor | list[torch.Tensor] | None = None
    w2_scale: torch.Tensor | list[torch.Tensor] | None = None
    w1_scale_bias: torch.Tensor | list[torch.Tensor] | None = None
    w2_scale_bias: torch.Tensor | list[torch.Tensor] | None = None
    w1_offset: torch.Tensor | None = None
    w2_offset: torch.Tensor | None = None
    # Shared-expert weights in the A5 MegaMoe layout, one tensor per shared
    # expert: w1 (2*intermediate, hidden) + scale (2*intermediate, k//2, 2),
    # w2 (hidden, intermediate) + scale (hidden, k//2, 2). Populated only when
    # shared-expert fusion into the MegaMoe operator is active.
    shared_w1: list[torch.Tensor] | None = None
    shared_w2: list[torch.Tensor] | None = None
    shared_w1_scale: list[torch.Tensor] | None = None
    shared_w2_scale: list[torch.Tensor] | None = None


@dataclass(frozen=True, slots=True)
class MoEFusedExpertsInput:
    """Top-level input for the routed experts pipeline."""

    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    weights: MoEWeights
    routing: MoeRouterInput
    quant: MoEQuantParams
    # The routed-expert layer owning the weights. The MLP stage reads the
    # quant-method-specific weights (e.g. ``w13_weight_list``) from here, so
    # quant methods do not need to thread every weight tensor through
    # ``build_fused_experts_input``.
    layer: torch.nn.Module | None = None
    activation: MoEActivation | str = MoEActivation.SILU
    need_trans: bool = False
    # Optional per-layer MoE LoRA state (vllm_ascend.lora MoELoRAContext).
    # ``Any`` avoids coupling the core contracts to the LoRA module; only the
    # unquant MLP path reads it, and only when a LoRA adapter is active.
    lora_context: Any = None


def build_fused_experts_input(
    *,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    layer=None,
    quant_type: QuantType,
    w1: torch.Tensor | list[torch.Tensor] | None = None,
    w2: torch.Tensor | list[torch.Tensor] | None = None,
    expert_map: torch.Tensor | None = None,
    global_redundant_expert_num: int = 0,
    mc2_mask: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    pertoken_scale: torch.Tensor | None = None,
    activation: MoEActivation | str = MoEActivation.SILU,
    need_trans: bool = False,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    comm_quant_mode: int | None = None,
    mxfp_act_quant_type: torch.dtype | None = None,
    mxfp_weight_quant_type: torch.dtype | None = None,
    mxfp_scale_dtype: torch.dtype | None = None,
    mxfp_per_token_scale_dtype: torch.dtype | None = None,
    mxfp_use_bf16: bool | None = None,
    is_per_channel_weight: bool = False,
    w1_scale: list[torch.Tensor] | torch.Tensor | None = None,
    w2_scale: list[torch.Tensor] | torch.Tensor | None = None,
    w1_scale_bias: list[torch.Tensor] | torch.Tensor | None = None,
    w2_scale_bias: list[torch.Tensor] | torch.Tensor | None = None,
    w1_offset: torch.Tensor | None = None,
    w2_offset: torch.Tensor | None = None,
    lora_context=None,
) -> MoEFusedExpertsInput:
    # Placement can change when the expert map is rebuilt. Check the current
    # layout here so all quantization methods use the same routing policy.
    thresholds = getattr(layer, "moe_range_mask_thresholds", None)
    use_expert_range_mask = (
        isinstance(thresholds, MoERangeMaskThresholds)
        and expert_map is not None
        and (
            topk_ids.numel() >= (thresholds.unquantized if quant_type == QuantType.NONE else thresholds.quantized)
            or (
                0 < topk_ids.numel() <= thresholds.small_bf16_ep2_max
                and quant_type == QuantType.NONE
                and hidden_states.dtype == torch.bfloat16
                and topk_weights.dtype == torch.float32
                and not apply_router_weight_on_input
                and layer.moe_config.ep_size == 2
            )
        )
        and layer.expert_placement_strategy == "linear"
        and not layer.moe_config.moe_parallel_config.enable_eplb
        and not layer.expert_map_manager.num_fused_shared_experts
        and getattr(layer, "_static_logical_to_local_slot", None) is None
    )
    return MoEFusedExpertsInput(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        # These params will be deprecated after 310p refactoring.
        weights=MoEWeights(
            w1=w1,
            w2=w2,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_scale_bias=w1_scale_bias,
            w2_scale_bias=w2_scale_bias,
            w1_offset=w1_offset,
            w2_offset=w2_offset,
        ),
        routing=MoeRouterInput(
            expert_map=expert_map,
            use_expert_range_mask=use_expert_range_mask,
            router_ids_in_range=use_expert_range_mask and getattr(layer, "router_ids_in_range", False) is True,
            global_redundant_expert_num=global_redundant_expert_num,
            mc2_mask=mc2_mask,
            apply_router_weight_on_input=apply_router_weight_on_input,
            pertoken_scale=pertoken_scale,
        ),
        activation=activation,
        need_trans=need_trans,
        layer=layer,
        quant=build_quant_params(
            quant_type=quant_type,
            comm_quant_mode=comm_quant_mode,
            mxfp_act_quant_type=mxfp_act_quant_type,
            mxfp_weight_quant_type=mxfp_weight_quant_type,
            mxfp_scale_dtype=mxfp_scale_dtype,
            mxfp_per_token_scale_dtype=mxfp_per_token_scale_dtype,
            mxfp_use_bf16=mxfp_use_bf16,
            is_per_channel_weight=is_per_channel_weight,
        ),
        lora_context=lora_context,
    )
