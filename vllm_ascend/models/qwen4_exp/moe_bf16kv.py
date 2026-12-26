# SPDX-License-Identifier: Apache-2.0
"""ModelSlim W4A4 routed experts for Qwen4 with BF16 KV cache."""

import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import MX_GROUP_SIZE, MX_SCALE_PACK_SIZE, MXFP4_VALUES_PER_BYTE
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


def _pack_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.numel():
        width = x.shape[-1]
        packed = x.new_empty((*x.shape[:-1], width // MXFP4_VALUES_PER_BYTE), dtype=torch.uint8)
        pairs = width // (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE)
        scales = x.new_empty((*x.shape[:-1], pairs, MX_SCALE_PACK_SIZE), dtype=torch.uint8)
        return packed, scales

    # 7 is the shared-exponent threshold (7/8 of the next power of two).
    # The largest representable E2M1 value remains 6.
    return torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=MX_GROUP_SIZE,
        scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
        dst_type_max=7.0,
        round_mode="round",
    )


class QwenBF16KVExperts(AscendW4A4MXFP4DynamicFusedMoEMethod):
    # Fused SwiGLU cannot select the scale and rounding policy for Down.
    fused_activations: frozenset[str] = frozenset()

    def _quant_hidden_states(self, hidden_states: torch.Tensor, dynamic_scale: torch.Tensor | None = None):
        if dynamic_scale is not None:
            return super()._quant_hidden_states(hidden_states, dynamic_scale)
        return _pack_activation(hidden_states)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return _pack_activation(hidden_states)
