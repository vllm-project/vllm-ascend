"""AscendC scalar Add for floating NPU tensors; preserve unsupported torch paths."""

import torch

from vllm_ascend.utils import enable_custom_op


def scalar_add(x: torch.Tensor, value: float = 1.0) -> torch.Tensor:
    if (
        x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.dim() <= 8
        and x.is_contiguous()
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "custom_scalar_add")
    ):
        return torch.ops._C_ascend.custom_scalar_add(x, value)
    return x + value
