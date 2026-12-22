# SPDX-License-Identifier: Apache-2.0
"""ModelSlim per-block MXFP4 activations for Qwen4 C4 routed experts on A5."""

import torch
import torch.nn.functional as F
import torch_npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.moe_utils import cumsum_group_list
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
from vllm_ascend.utils import dispose_tensor

# Largest QSA packer width. Each tile contains whole MX groups from one token.
_PACK_TILE_WIDTH = 256

# CANN grouped matmul modes for a single output split by expert along M.
_GMM_SINGLE_OUTPUT = 2
_GMM_GROUP_BY_M = 0
_CUMULATIVE_GROUP_LIST = 0


def pack_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the row axis and the packer's innermost E8M0 scale pairs for GMM."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"Expected a BF16 activation matrix, got {x.shape} {x.dtype}")
    packed, scales = quantize_qsa_mxfp4(x.unflatten(-1, (-1, _PACK_TILE_WIDTH)))
    return packed.flatten(1), scales.view(torch.uint8).flatten(1, -2)


def swiglu_bf16(gate_up: torch.Tensor) -> torch.Tensor:
    """Round once after the FP32 product and release the projections before packing."""
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate) * up).to(torch.bfloat16)


class Qwen4ModelSlimMXFP4MoE(AscendW4A4MXFP4DynamicFusedMoEMethod):
    """TP1, local dispatch. Down projection and expert routing are inherited."""

    def _quant_hidden_states(self, hidden_states, dynamic_scale=None):
        if dynamic_scale is not None:
            raise RuntimeError("ModelSlim MXFP4 requires unquantized local expert inputs")
        return pack_activation(hidden_states)

    def apply_gmm1(self, mlp_compute_input: MoEMlpComputeInput):
        x = mlp_compute_input.hidden_states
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
            raise ValueError("Qwen4 C4 ModelSlim expert activation must be SiLU")
        act = swiglu_bf16(self.apply_gmm1(mlp_compute_input))
        return self.apply_act_quant(mlp_compute_input, act)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return pack_activation(hidden_states)
