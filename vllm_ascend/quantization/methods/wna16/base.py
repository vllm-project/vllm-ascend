#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Shared execution for weight-only, full-precision-activation MoE schemes."""

from typing import Any

import torch
import torch_npu

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts  # noqa: F401
from vllm_ascend.utils import dispose_tensor

from ..base import AscendMoEScheme


class AscendWNA16FusedMoEMethod(AscendMoEScheme):
    """Share dispatch and grouped-matmul execution across WNA16 schemes."""

    supports_eplb = False
    act_quant_type: torch.dtype | None = None
    fused_activations = frozenset()

    W13_WEIGHT_NAME = "w13_weight"
    W2_WEIGHT_NAME = "w2_weight"
    GMM_SPLIT_ITEM = 2
    USE_OFFSET = False

    def prepare_topk_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        return topk_ids

    def get_fused_experts_input_kwargs(self, x: torch.Tensor) -> dict[str, Any]:
        return {}

    def apply(
        self,
        layer: "AscendRoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=self.prepare_topk_ids(topk_ids),
                layer=layer,
                quant_type=self.quant_type,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
                **self.get_fused_experts_input_kwargs(x),
            ),
            quant_method=self,
        )

    def _get_layer(self, mlp_compute_input: MoEMlpComputeInput) -> torch.nn.Module:
        layer = mlp_compute_input.layer
        assert layer is not None
        return layer

    def get_gmm1_group_list_and_type(
        self, mlp_compute_input: MoEMlpComputeInput
    ) -> tuple[torch.Tensor, int | None]:
        return mlp_compute_input.group_list, mlp_compute_input.group_list_type

    def get_gmm_output_dtype(self, mlp_compute_input: MoEMlpComputeInput) -> torch.dtype:
        return mlp_compute_input.hidden_states.dtype

    def _grouped_matmul(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor | None,
        group_list: torch.Tensor,
        group_list_type: int | None,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        kwargs: dict[str, Any] = {
            "x": [hidden_states],
            "weight": [weight],
            "antiquant_scale": [scale],
            "split_item": self.GMM_SPLIT_ITEM,
            "group_type": 0,
            "group_list": group_list,
            "output_dtype": output_dtype,
        }
        if group_list_type is not None:
            kwargs["group_list_type"] = group_list_type
        if offset is not None:
            kwargs["antiquant_offset"] = [offset]
        return torch_npu.npu_grouped_matmul(**kwargs)[0]

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        layer = self._get_layer(mlp_compute_input)
        group_list, group_list_type = self.get_gmm1_group_list_and_type(mlp_compute_input)
        offset = layer.w13_weight_offset if self.USE_OFFSET else None
        hidden_states = self._grouped_matmul(
            mlp_compute_input.hidden_states,
            getattr(layer, self.W13_WEIGHT_NAME),
            layer.w13_weight_scale,
            offset,
            group_list,
            group_list_type,
            self.get_gmm_output_dtype(mlp_compute_input),
        )
        dispose_tensor(mlp_compute_input.hidden_states)
        return hidden_states

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return hidden_states, None

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = self._get_layer(mlp_compute_input)
        offset = layer.w2_weight_offset if self.USE_OFFSET else None
        return self._grouped_matmul(
            hidden_states,
            getattr(layer, self.W2_WEIGHT_NAME),
            layer.w2_weight_scale,
            offset,
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
            self.get_gmm_output_dtype(mlp_compute_input),
        )
