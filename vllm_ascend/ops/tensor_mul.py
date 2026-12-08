"""Ascend C tensor Mul for equal shapes and per-row gating broadcasts.

Adapted from PR #16339's custom Muls; both operands remain device tensors.
"""

import torch

from vllm_ascend.utils import enable_custom_op


def tensor_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    compatible = (
        x.device.type == "npu"
        and x.device == y.device
        and x.dtype == y.dtype
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.dim() <= 8
        and x.is_contiguous()
        and y.is_contiguous()
    )
    if compatible:
        if x.shape != y.shape and x.dim() == y.dim() == 2 and x.shape[1] == 1 and x.shape[0] == y.shape[0]:
            x, y = y, x
        supported_shape = x.shape == y.shape or (
            x.dim() == y.dim() == 2 and x.shape[0] == y.shape[0] and y.shape[1] == 1 and x.shape[1] > 0
        )
        if supported_shape and enable_custom_op() and hasattr(torch.ops._C_ascend, "custom_tensor_mul"):
            return torch.ops._C_ascend.custom_tensor_mul(x, y)
    return x * y
