"""AscendC INT32 Abs for MoE indices with original torch fallback."""

import torch

from vllm_ascend.utils import enable_custom_op


def int32_abs(x: torch.Tensor) -> torch.Tensor:
    if (
        x.device.type == "npu"
        and x.dtype == torch.int32
        and x.dim() <= 8
        and x.is_contiguous()
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "custom_int32_abs")
    ):
        return torch.ops._C_ascend.custom_int32_abs(x)
    return torch.abs(x)
