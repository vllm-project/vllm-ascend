"""Materialize strided INT32/INT64 Index inputs with an A3 AscendC DMA kernel."""

import torch

from vllm_ascend.utils import enable_custom_op


def index_slice(x: torch.Tensor) -> torch.Tensor:
    """Return contiguous index values without changing the Index operation."""
    if x.is_contiguous():
        return x
    if (
        x.device.type == "npu"
        and x.dtype in (torch.int32, torch.int64)
        and x.dim() == 2
        and x.stride(1) == 1
        and x.stride(0) >= 0
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "custom_index_slice")
    ):
        return torch.ops._C_ascend.custom_index_slice(x)
    return x.contiguous()
