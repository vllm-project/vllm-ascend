# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-forward owner maps for LoRA-adapted DeepSeek V4 compressors."""

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend.ops.triton.compressor.dsv4_compressor import (
    ProjectedCompressorOwners,
    build_projected_compressor_owners,
)

_PROJECTED_OWNERS_CACHE_KEY = "dsv4_projected_compressor_owners_cache"


def get_or_build_projected_owners(
    cu_seqlens: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    num_tokens: int,
    num_outputs: int,
    compress_ratio: int,
) -> ProjectedCompressorOwners | None:
    if not is_forward_context_available() or cu_seqlens.device.type != "npu":
        return None
    cache = get_forward_context().additional_kwargs.setdefault(_PROJECTED_OWNERS_CACHE_KEY, {})
    key = (
        compress_ratio,
        cu_seqlens.data_ptr(),
        cu_seqlens.shape,
        start_pos.data_ptr(),
        start_pos.shape,
        num_tokens,
        num_outputs,
    )
    entry = cache.get(key)
    if entry is not None:
        return entry[2]
    owners = build_projected_compressor_owners(
        cu_seqlens,
        start_pos,
        num_tokens=num_tokens,
        num_outputs=num_outputs,
        compress_ratio=compress_ratio,
    )
    # Retain input references for the forward-context lifetime so the allocator
    # cannot reuse their data pointers for different metadata within the step.
    cache[key] = (cu_seqlens, start_pos, owners)
    return owners
