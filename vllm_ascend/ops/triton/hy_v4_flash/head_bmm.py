# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly head bmm."""

import torch
import torch_npu

TRANSPOSE_BMM_MAX_TOKENS = 65536


def head_bmm(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply [T, H, I] by [H, I, O], preserving the existing NPU dispatch."""
    if (
        tokens.device.type == "npu"
        and tokens.dtype == weight.dtype == torch.bfloat16
        and 0 < tokens.shape[0] < TRANSPOSE_BMM_MAX_TOKENS
        and hasattr(torch_npu, "npu_transpose_batchmatmul")
    ):
        return torch_npu.npu_transpose_batchmatmul(tokens, weight, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
    return torch.bmm(tokens.transpose(0, 1).contiguous(), weight).transpose(0, 1)
