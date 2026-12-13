# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly draft swiglu quant."""

import torch
import torch_npu


def draft_swiglu_quant(gate_up: torch.Tensor, scale_alg: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CANN SwiGLU MXFP8 payload/scales without overwriting gate_up."""
    return torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        swiglu_mode=0,
        dst_type=torch.float8_e4m3fn,
        scale_alg=scale_alg,
    )
