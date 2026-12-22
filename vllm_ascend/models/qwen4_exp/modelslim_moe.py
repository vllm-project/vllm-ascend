# SPDX-License-Identifier: Apache-2.0
"""ModelSlim MXFP4 activations for Qwen4 and Qwen3.8-Flash-Next C4 experts."""

import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list
from vllm_ascend.ops.triton.qwen4_exp.moe_mxfp4 import pack_activation
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
from vllm_ascend.utils import dispose_tensor

# CANN grouped matmul modes for a single output split by expert along M.
_GMM_SINGLE_OUTPUT = 2
_GMM_GROUP_BY_M = 0
_CUMULATIVE_GROUP_LIST = 0


def swiglu_bf16(gate_up: torch.Tensor) -> torch.Tensor:
    """Round once after the FP32 product and release the projections before packing."""
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate) * up).to(torch.bfloat16)


class Qwen4ModelSlimMXFP4MoE(AscendW4A4MXFP4DynamicFusedMoEMethod):
    """Pack local inputs or reuse the exact bytes sent by the EP dispatcher."""

    quantize_expert_input = staticmethod(pack_activation)

    def __init__(self):
        super().__init__()
        config = get_current_vllm_config()
        self.use_ep = config.parallel_config.enable_expert_parallel
        if self.use_ep and use_cann_megamoe(config):
            raise ValueError("Qwen C4 ModelSlim experts require standard MC2. Set enable_fused_mc2=0.")

    def get_fused_mc2_weights(self, layer):
        # Fused dispatch + MLP would bypass both activation quantizers.
        raise ValueError("Fused MC2 bypasses ModelSlim MXFP4. Set enable_fused_mc2=0.")

    def _quant_hidden_states(self, hidden_states, dynamic_scale=None):
        if dynamic_scale is None:
            return pack_activation(hidden_states)
        return super()._quant_hidden_states(hidden_states, dynamic_scale)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        if self.use_ep:
            # The base GMM keeps prequantized dispatch buffers alive until it consumes them.
            return super().apply_gmm1(mlp_compute_input)
        x = mlp_compute_input.hidden_states
        if mlp_compute_input.dynamic_scale is not None:
            raise ValueError("Local Qwen C4 experts expect unquantized BF16 inputs")
        packed, scales = self._quant_hidden_states(x, mlp_compute_input.dynamic_scale)
        dispose_tensor(x)
        layer = mlp_compute_input.layer
        assert layer is not None
        ends = cumsum_group_list(
            mlp_compute_input.group_list, mlp_compute_input.group_list_type, _CUMULATIVE_GROUP_LIST
        )
        return torch_npu.npu_grouped_matmul(
            x=[packed],
            weight=[layer.w13_weight],
            scale=[layer.w13_weight_scale],
            per_token_scale=[scales],
            split_item=_GMM_SINGLE_OUTPUT,
            group_type=_GMM_GROUP_BY_M,
            group_list=ends,
            group_list_type=_CUMULATIVE_GROUP_LIST,
            output_dtype=torch.float32,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            x_dtype=torch_npu.float4_e2m1fn_x2,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
        )[0]

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        if mlp_compute_input.activation != MoEActivation.SILU:
            raise ValueError("Qwen C4 ModelSlim expert activation must be SiLU")
        gate_up = self.apply_gmm1(mlp_compute_input)
        if self.use_ep:
            return pack_activation(gate_up, mlp_compute_input.group_list, mlp_compute_input.group_list_type)
        act = swiglu_bf16(gate_up)
        return self.apply_act_quant(mlp_compute_input, act)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return pack_activation(hidden_states)
