# SPDX-License-Identifier: Apache-2.0
"""Build a compact Union mapping from the scheduler's host block IDs."""

import numpy as np


class IncompleteUnionPageTable(ValueError):
    """A scheduler length upper bound extends beyond the allocated manager blocks."""


def collect_union_pages(
    manager_blocks: list[list[int]],
    seq_lens: list[int],
    manager_block_size: int,
    kernel_block_stride: int,
) -> np.ndarray:
    """Collect sorted physical kernel pages referenced by the live request prefixes."""
    page_size = 128
    pages_per_block = manager_block_size // page_size
    if manager_block_size <= 0 or manager_block_size % page_size or kernel_block_stride < pages_per_block:
        raise ValueError("Invalid Union manager to kernel block geometry")
    if len(manager_blocks) != len(seq_lens):
        raise ValueError("Union request count mismatch")
    live_pages = []
    offsets = np.arange(pages_per_block, dtype=np.int64)
    for blocks, length in zip(manager_blocks, seq_lens):
        needed = (length + page_size - 1) // page_size
        manager_count = (needed + pages_per_block - 1) // pages_per_block
        if len(blocks) < manager_count:
            raise IncompleteUnionPageTable("Missing manager block for live Union page")
        ids = np.asarray(blocks[:manager_count], dtype=np.int64)
        expanded = (ids[:, None] * kernel_block_stride + offsets).ravel()[:needed]
        if length < 0 or np.any(ids < 0):
            raise ValueError("Union page outside the cache pool")
        live_pages.append(expanded)
    return np.unique(np.concatenate(live_pages)) if live_pages else np.empty(0, dtype=np.int64)
