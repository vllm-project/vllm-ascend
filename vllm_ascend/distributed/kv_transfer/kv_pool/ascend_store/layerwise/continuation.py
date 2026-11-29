# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page selection for resuming an offloaded prefill chunk."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta


def continuation_window_pages(
    request: ReqMeta,
    end: int,
    coordinator: AscendStoreCoordinator | None,
    dcp_size: int,
    reused_groups: Collection[int],
) -> list[tuple[int, int, Sequence[int] | np.ndarray, slice]]:
    """Return logical page ranges needed to resume each rotating sliding-window group."""
    # This calculation uses the spec page size. AscendStore also scales
    # sliding-window group page sizes under DCP, so require DCP=1 here.
    if coordinator is None or dcp_size != 1:
        return []
    if not reused_groups or end <= 0 or not request.num_prompt_tokens:
        return []
    blocks: Sequence[Sequence[int] | np.ndarray] = request.block_ids_by_group
    if request.block_ids_by_group_np is not None:
        blocks = request.block_ids_by_group_np
    pages = []
    for spec, groups, manager in coordinator.attention_groups:
        if manager is not SlidingWindowManager:
            continue
        first = max(0, end - spec.num_retained_tokens) // spec.block_size
        stop = cdiv(end, spec.block_size)
        for group in groups:
            if group not in reused_groups:
                continue
            ids = blocks[group]
            pages.append((group, spec.block_size, ids, slice(first, stop)))
    return pages


def _validate_window_endpoint(
    request: ReqMeta, group: int, ids: Sequence[int] | np.ndarray, window: slice, *, private_tail: bool = False
) -> None:
    if (window.start < window.stop or private_tail) and (window.stop > len(ids) or ids[window.stop - 1] == 0):
        raise ValueError(f"Window endpoint has no allocated page: request={request.req_id} group={group}")


def apply_sliding_window_masks(
    request: ReqMeta,
    windows: Sequence[tuple[int, int, Sequence[int] | np.ndarray, slice]],
    masks: list[Sequence[bool] | None],
    *,
    checkpoint_hash_block_size: int | None = None,
) -> None:
    """Select allocated live-window pages and optionally retain checkpoint pages."""
    private_tail = checkpoint_hash_block_size is not None and (
        request.target_token_len > len(request.block_hashes) * checkpoint_hash_block_size
    )
    for group, block_size, ids, window in windows:
        _validate_window_endpoint(request, group, ids, window, private_tail=private_tail)
        mask = np.zeros(len(ids), dtype=np.bool_)

        if checkpoint_hash_block_size is not None:
            checkpoint = masks[group]
            limit = min(len(ids), request.save_end_token // block_size)
            if checkpoint is None:
                mask[:limit] = True
            else:
                limit = min(limit, len(checkpoint))
                mask[:limit] = checkpoint[:limit]

        mask[window] = True
        mask &= np.not_equal(ids, 0)
        masks[group] = cast(Sequence[bool], mask)


def continuation_load_masks(
    request: ReqMeta,
    cached_tokens: int,
    block_sizes: Sequence[int],
    masks: tuple[Sequence[bool] | None, ...] | None,
    windows: Sequence[tuple[int, int, Sequence[int] | np.ndarray, slice]],
    reused_state_groups: Collection[int],
) -> tuple[Sequence[bool] | None, ...] | None:
    """For resumed chunks, replace checkpoint masks with the live window or the recurrent endpoint."""
    if not windows and not reused_state_groups:
        return masks
    result: list[Sequence[bool] | None] = list(masks) if masks is not None else [None] * len(block_sizes)
    if windows:
        apply_sliding_window_masks(request, windows, result)
    # Mamba restores one state snapshot. At an aligned endpoint the mask
    # selects the last full page. GVA handles a partial page separately.
    for group_id in reused_state_groups:
        block_ids = request.block_ids_by_group[group_id]
        mask = [False] * len(block_ids)
        full_blocks, tail_tokens = divmod(cached_tokens, block_sizes[group_id])
        last_full_block = full_blocks - 1
        if tail_tokens == 0 and 0 <= last_full_block < len(block_ids) and block_ids[last_full_block] != 0:
            mask[last_full_block] = True
        result[group_id] = mask
    return tuple(result)
