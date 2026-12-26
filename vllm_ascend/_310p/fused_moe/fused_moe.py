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
import torch
import torch_npu
from vllm.model_executor.layers.fused_moe import SharedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.moe_comm_method import _moe_config_key, _MoECommMethods
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import _should_trans_nz, maybe_trans_nz

from .moe_comm_method import AllGatherCommImpl310
from .shared_experts import configure_shared_experts_310


class AscendUnquantizedFusedMoEMethod310(UnquantizedFusedMoEMethod):
    """Unquantized MoE method with 310P-specific kernels.

    The MLP stage is orchestrated by ``apply_moe_mlp`` through the same
    gmm1 / act_quant / gmm2 hooks as the quantized schemes. This class
    duck-types the hook interface instead of inheriting ``AscendMoEScheme``
    because it must extend the upstream ``UnquantizedFusedMoEMethod``.
    """

    quant_type = QuantType.NONE

    def __init__(self, moe: FusedMoEConfig | None = None):
        super().__init__(moe=moe)
        if moe is not None:
            if moe.has_bias:
                raise NotImplementedError("Ascend 310P unquantized MoE does not support expert biases (has_bias=True).")
            if not self.supports_fused_activation(moe.activation):
                act_name = getattr(moe.activation, "value", moe.activation)
                raise NotImplementedError(
                    f"Ascend 310P unquantized MoE only supports the swiglu (silu) activation, but got {act_name}."
                )

    @property
    def is_monolithic(self) -> bool:
        return False

    def maybe_make_prepare_finalize(self, routing_tables=None):
        # Ascend 310P uses its own MoE communication and forward_impl path.
        # Do not let upstream modular-kernel initialization replace it.
        return None

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)

        for name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, name)
            transposed = self._maybe_pad_weight(weight.data).transpose(1, 2).contiguous()
            if weight.shape != transposed.shape and _should_trans_nz(transposed):
                # NZ packing reads the NPU storage's base shape. Reusing the
                # pre-transpose storage here would pack a rectangular matrix
                # with its old dimensions.
                weight.data = transposed
            else:
                replace_parameter(layer, name, transposed)
            getattr(layer, name).data = maybe_trans_nz(getattr(layer, name).data)

    def supports_fused_activation(self, activation) -> bool:
        """310P MoE only supports the swiglu (silu) activation."""
        return getattr(activation, "value", activation) in ("silu", "swiglu")

    def get_mlp_weights(self, layer):
        """Standard MLP-layout weights, returned as a ``(w1, w2)`` tuple."""
        return layer.w13_weight, layer.w2_weight

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        activation = mlp_compute_input.activation
        act_name = getattr(activation, "value", activation)
        raise NotImplementedError(
            f"Ascend 310P unquantized MoE only supports the swiglu (silu) activation, but got {act_name}."
        )

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        """Fused gmm1 (gate/up projection) + swiglu, no activation quant."""
        layer = mlp_compute_input.layer
        assert layer is not None
        w1, _ = self.get_mlp_weights(layer)
        # 310P weights are pre-transposed to (E, hidden, inter) + NZ in
        # ``process_weights_after_loading``, so no ``need_trans`` handling is
        # required here (310P never sets ``need_trans``).
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[mlp_compute_input.hidden_states],
            weight=[w1],
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]
        return torch_npu.npu_swiglu(gate_up_out), None

    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        """down projection (gmm2)."""
        layer = mlp_compute_input.layer
        assert layer is not None
        _, w2 = self.get_mlp_weights(layer)
        return torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w2],
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]

    def apply(
        self,
        layer: "AscendRoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        topk_weights = topk_weights.to(x.dtype)

        moe_comm_method = _EXTRA_CTX.moe_comm_method
        final_hidden_states = moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=layer.activation,
            ),
            quant_method=self,
        )
        return final_hidden_states


class AscendRoutedExperts310(AscendRoutedExperts):
    def __init__(self, *args, n_shared_experts: int = 0, **kwargs):
        super().__init__(*args, n_shared_experts=n_shared_experts, **kwargs)
        if self.quant_config is None:
            # Preserve the pre-refactor BF16 lifecycle: let upstream create
            # weights first, then install the Ascend execution method.
            self._replace_quant_method(
                AscendUnquantizedFusedMoEMethod310(
                    self.moe_config,
                )
            )


class AscendMoERunner310(AscendMoERunner):
    @property
    def _shared_gate_add_enabled(self) -> bool:
        # The 310P finish hook returns gated shared output, not a combined
        # routed/shared result. Keep the inherited runner's ordinary tail add.
        return False

    def __init__(
        self,
        layer_name,
        moe_config,
        router,
        routed_experts,
        enable_dbo=False,
        gate=None,
        shared_experts=None,
        shared_expert_gate=None,
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=1,
        n_shared_experts: int = 0,
        divide_shared_output_in_fp16=False,
        routed_scale_mode=None,
    ):
        super().__init__(
            layer_name=layer_name,
            moe_config=moe_config,
            router=router,
            routed_experts=routed_experts,
            enable_dbo=enable_dbo,
            gate=gate,
            shared_experts=shared_experts,
            shared_expert_gate=shared_expert_gate,
            routed_input_transform=routed_input_transform,
            routed_output_transform=routed_output_transform,
            routed_scaling_factor=routed_scaling_factor,
            divide_shared_output_in_fp16=divide_shared_output_in_fp16,
            routed_scale_mode=routed_scale_mode,
        )
        gate_weight = getattr(gate, "weight", None)
        if isinstance(gate_weight, torch.Tensor) and gate_weight.dtype == torch.float16:
            # Keep the 310P gate weight in FP16 NZ format at load time.
            gate.precast_fp32_weight = False

        if self.ascend_shared_experts is not None:
            configure_shared_experts_310(self.ascend_shared_experts)
        _MoECommMethods[_moe_config_key(MoECommType.ALLGATHER, self.moe_config)] = AllGatherCommImpl310(self.moe_config)

    def _compute_router_logits(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        gate = self.gate
        assert gate is not None
        gate_weight = getattr(gate, "weight", None)
        if (
            hidden_states.dtype == torch.float16
            and isinstance(gate_weight, torch.Tensor)
            and gate_weight.dtype == torch.float16
        ):
            gate_out = gate(hidden_states)
            return gate_out[0] if isinstance(gate_out, tuple) else gate_out
        return super()._compute_router_logits(hidden_states, router_logits)
