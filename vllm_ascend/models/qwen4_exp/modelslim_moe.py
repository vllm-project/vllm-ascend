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


def pack_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack 32-channel groups, preserving the A5 GMM byte and scale layout."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[-1] not in (512, 2048):
        raise ValueError(f"Expected BF16 Qwen4 routed activation [N, 2048 or 512], got {x.shape} {x.dtype}")
    rows, width = x.shape
    # Each 256-wide tile contains eight independent groups, with no row crossing.
    # This kernel implements the same staged BF16 minmax scale and midpoint
    # rounding away from zero as ModelSlim's MXFP4 fake-quant linear.
    q, s = quantize_qsa_mxfp4(x.reshape(rows * (width // 256), 256))
    return q.reshape(rows, width // 2), s.view(torch.uint8).reshape(rows, width // 64, 2)


def project_gate_up(x, xs, weight, weight_scale, ends):
    """Keep both projections in FP32 up to the completed SwiGLU product."""
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=[weight_scale],
        per_token_scale=[xs],
        split_item=2,
        group_type=0,
        group_list=ends,
        group_list_type=0,
        output_dtype=torch.float32,
        scale_dtype=torch_npu.float8_e8m0fnu,
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        x_dtype=torch_npu.float4_e2m1fn_x2,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
    )[0]


def swiglu_bf16(gate_up: torch.Tensor) -> torch.Tensor:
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
        ends = cumsum_group_list(mlp_compute_input.group_list, mlp_compute_input.group_list_type, 0)
        return project_gate_up(packed, scales, layer.w13_weight, layer.w13_weight_scale, ends)

    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):
        if mlp_compute_input.activation != MoEActivation.SILU:
            raise ValueError("Qwen4 C4 ModelSlim expert activation must be SiLU")
        act = swiglu_bf16(self.apply_gmm1(mlp_compute_input))
        return self.apply_act_quant(mlp_compute_input, act)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return pack_activation(hidden_states)
