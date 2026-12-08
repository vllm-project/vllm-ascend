"""AscendC row gather for the RoPE cosine/sine cache."""

import torch

from vllm_ascend.ops.index_slice import index_slice
from vllm_ascend.utils import enable_custom_op


def rope_cache_index(cache: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Read complete cache rows; retain advanced Index for unsupported inputs."""
    if (
        cache.device.type == "npu"
        and positions.device == cache.device
        and cache.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and cache.dim() == 2
        and cache.shape[0] > 0
        and 0 < cache.shape[1] <= 4096
        and cache.is_contiguous()
        and positions.dtype == torch.int64
        and positions.dim() == 2
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "custom_rope_cache_index")
    ):
        return torch.ops._C_ascend.custom_rope_cache_index(cache, index_slice(positions))
    return cache[positions]
