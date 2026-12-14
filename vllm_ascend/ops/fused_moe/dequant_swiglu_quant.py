# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
import torch_npu

_MAX_FP32 = torch.finfo(torch.float32).max


def clipped_swiglu_mode_and_limit(clamp_limit: float, use_gate_up_mode: bool) -> tuple[int, float]:
    if not use_gate_up_mode:
        return 1, clamp_limit
    # Mode 2 requires a positive limit. FP32 max leaves finite inputs unclamped
    # and preserves the configured SwiGLU alpha and bias.
    return 2, _MAX_FP32 if clamp_limit == 0.0 else clamp_limit


def shared_dequant_swiglu_quant(
    x: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: torch.Tensor,
    clamp_limit: float,
    *,
    use_gate_up_mode: bool,
    glu_alpha: float,
    glu_bias: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a shared expert's concatenated gate/up without grouping."""
    num_tokens, width = x.shape
    if num_tokens == 0:
        return x.new_empty((0, width // 2), dtype=torch.int8), x.new_empty((0,), dtype=torch.float32)

    mode, limit = clipped_swiglu_mode_and_limit(clamp_limit, use_gate_up_mode)
    return torch_npu.npu_dequant_swiglu_quant(
        x=x,
        weight_scale=weight_scale.flatten(),
        activation_scale=activation_scale,
        group_index=None,
        activate_left=True,
        quant_mode=1,
        swiglu_mode=mode,
        clamp_limit=limit,
        glu_alpha=glu_alpha,
        glu_bias=glu_bias,
    )
