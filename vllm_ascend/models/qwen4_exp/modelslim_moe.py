# SPDX-License-Identifier: Apache-2.0
"""Qwen4 and Qwen3.8-Flash-Next C4 routed experts."""

import torch

from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.qwen_mxfp4 import quantize_qwen_mxfp4
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod


class Qwen4ModelSlimMXFP4MoE(AscendW4A4MXFP4DynamicFusedMoEMethod):
    # The fused GMM1/SwiGLU path cannot select the FP4 scale and rounding
    # policy. Use the standard staged MLP. MegaMoE owns its own activation.
    fused_activations: frozenset[str] = frozenset()

    def _quant_hidden_states(self, hidden_states: torch.Tensor, dynamic_scale: torch.Tensor | None = None):
        if dynamic_scale is not None:
            # EP dispatch may already have packed the input and its scales.
            return super()._quant_hidden_states(hidden_states, dynamic_scale)
        return quantize_qwen_mxfp4(hidden_states)

    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):
        return quantize_qwen_mxfp4(hidden_states)
