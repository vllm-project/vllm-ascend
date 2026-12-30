"""Batched Ascend DMA on the caller-selected NPU stream."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

# Direction codes used by _C_ascend.swap_blocks_batch.
DIRECTION_H2D = 0
DIRECTION_D2H = 1


class BatchMemcpyParams(NamedTuple):
    src_bases: np.ndarray
    dst_bases: np.ndarray
    block_bytes: np.ndarray
    direction: int


def build_params(
    src_caches: dict[str, torch.Tensor],
    dst_caches: dict[str, torch.Tensor],
    direction: int,
) -> BatchMemcpyParams:
    """Cache the base pointers and byte strides of corresponding block buffers."""
    assert list(src_caches) == list(dst_caches), "Source and destination cache keys must match in order"
    src_bases, dst_bases, block_bytes = [], [], []
    for src, dst in zip(src_caches.values(), dst_caches.values()):
        src_bytes = src.stride(0) * src.element_size()
        assert src_bytes == dst.stride(0) * dst.element_size(), "Per-block byte sizes must match"
        src_bases.append(src.data_ptr())
        dst_bases.append(dst.data_ptr())
        block_bytes.append(src_bytes)
    return BatchMemcpyParams(
        np.asarray(src_bases, dtype=np.int64),
        np.asarray(dst_bases, dtype=np.int64),
        np.asarray(block_bytes, dtype=np.int64),
        direction,
    )


def copy_blocks(src_ids: list[int], dst_ids: list[int], params: BatchMemcpyParams) -> None:
    """Submit DMA on the current NPU stream."""
    assert len(src_ids) == len(dst_ids), "Source and destination block counts must match"
    if not src_ids:
        return
    # Merge a run only when both sides advance by one. A reused prefix may
    # fan out to several destinations, and either pool may be fragmented.
    source = np.asarray(src_ids, dtype=np.int64)
    target = np.asarray(dst_ids, dtype=np.int64)
    # Match kSmallAsyncCopyLimit in swap_blocks_batch. Small descriptor
    # lists (notably 8 PCA blocks x K/V) already fit one queued command.
    # Computing run boundaries on the host costs more than it saves there.
    lengths = None
    if len(src_ids) > 1 and len(src_ids) * params.block_bytes.size > 16:
        breaks = np.flatnonzero((np.diff(source) != 1) | (np.diff(target) != 1)) + 1
        if breaks.size < len(src_ids) - 1:
            starts = np.concatenate(([0], breaks))
            lengths = np.diff(starts, append=len(src_ids))
            source, target = source[starts], target[starts]
    block_bytes = params.block_bytes[:, None]
    src = params.src_bases[:, None] + block_bytes * source
    dst = params.dst_bases[:, None] + block_bytes * target
    if lengths is None:
        sizes = np.broadcast_to(block_bytes, src.shape).ravel().copy()
    else:
        sizes = (block_bytes * lengths).ravel()
    # The small-copy path queues descriptors on the same stream without
    # draining preceding PCA/quantization work on the host.
    torch.ops._C_ascend.swap_blocks_batch(
        torch.from_numpy(src.ravel()), torch.from_numpy(dst.ravel()), torch.from_numpy(sizes), params.direction, True
    )
