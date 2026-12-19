# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Configurable watermarks for the HiSparse residency coordinator.

Core keeps one tenth of the KV cache block pool free for restoring imported
pages (``transition_watermark``) and releases every clean page of a request
that can read from Host rows. With three 1M-token requests in a 25,861-block
pool the tenth left the third request 16 percent on Host, so the batch ran on
the row-fetch decode graph.

``VLLM_ASCEND_HISPARSE_TRANSITION_WATERMARK`` (default 0.03) sets the
transition watermark to that share of the pool, never below the hot-region
cost of one request. ``VLLM_ASCEND_HISPARSE_PIN_WATERMARK`` (default 0.01,
below the transition watermark so that a completed import leaves the pool
above it) keeps the pages of a Host-readable request pinned while the pool holds that
many free blocks. Below the line the request releases pages tail first until
the pool reaches it again. The same line applies when a restore completes:
while the pool has room, pages that arrived from Host stay pinned instead of
going back to the free queue, from where the next import would take them and
leave the running batch on the row-fetch decode graph.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from vllm.logger import logger
from vllm.v1.hisparse.coordinator import HiSparseCoordinator

from vllm_ascend import envs

# Lines of the Core methods that the copies below are derived from.
_INIT_ANCHORS = (
    "hot_cost = sum(manager.blocks_per_request for manager in hot_managers)",
    "self.transition_watermark = max(",
    "hot_cost, kv_cache_config.num_blocks // 10",
)
_RESIDENCY_ANCHORS = (
    "self._adopt_pending_copies(request_id, state)",
    "if not self._can_read_from_host(request_id):",
    "and not self._fills_admission_window(",
    "self._unpin_clean_pages(request_id, state)",
)
_UNPIN_ANCHORS = (
    "if not state.pinned_clean:",
    "self._unpin_pages(request_id, state, sorted(",
    "state.pinned_clean, reverse=True",
)
_COMPLETE_ANCHORS = (
    "clean_runs: list[tuple[str, list[int]]] = []",
    "if pending.restore:",
    "self._record_copy(request_id, page_idx, pending.host_block)",
    "self._unpin_pages(request_id, self.request_states[request_id], pages)",
)
_PATCH_APPLIED = "_ascend_watermarks_applied"
_PIN_MIN_FREE_BLOCKS = "_ascend_pin_min_free_blocks"


def _upstream_unchanged(function: Any, anchors: tuple[str, ...]) -> bool:
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        # Without source access the patch cannot be checked; keep the behaviour
        # validated on the supported vLLM version.
        return True
    return all(anchor in source for anchor in anchors)


@functools.wraps(HiSparseCoordinator.__init__)
def __init__(self: HiSparseCoordinator, kv_cache_config: Any, *args: Any, **kwargs: Any) -> None:
    _ORIGINAL_INIT(self, kv_cache_config, *args, **kwargs)
    num_blocks = kv_cache_config.num_blocks
    if self.transition_watermark:
        transition = envs.VLLM_ASCEND_HISPARSE_TRANSITION_WATERMARK
        hot_cost = sum(manager.blocks_per_request for manager in self.hot_managers)
        self.transition_watermark = max(hot_cost, int(num_blocks * transition))
    setattr(self, _PIN_MIN_FREE_BLOCKS, int(num_blocks * envs.VLLM_ASCEND_HISPARSE_PIN_WATERMARK))


@functools.wraps(HiSparseCoordinator.update_residency)
def update_residency(self: HiSparseCoordinator, request_id: str) -> None:
    """Core's per-step residency policy with the pin watermark."""
    if not self.resident_managers:
        return
    min_free_blocks = getattr(self, _PIN_MIN_FREE_BLOCKS, 0)
    state = self._get_request_state(request_id)
    self._adopt_pending_copies(request_id, state)
    if not self._can_read_from_host(request_id):
        if self.gpu_pool.get_num_free_blocks() >= self.transition_watermark and not self._fills_admission_window(
            request_id
        ):
            return
        for manager in self.hot_managers:
            manager.require_hot(request_id)
        return
    if min_free_blocks and self.gpu_pool.get_num_free_blocks() >= min_free_blocks:
        # The pool has room for imports: keep the pages pinned so the request
        # keeps reading from the device instead of Host rows.
        return
    self._unpin_clean_pages(request_id, state, min_free_blocks)


@functools.wraps(HiSparseCoordinator._unpin_clean_pages)
def _unpin_clean_pages(self: HiSparseCoordinator, request_id: str, state: Any, min_free_blocks: int = 0) -> None:
    """Release clean pages, tail first, until the pool holds ``min_free_blocks``."""
    if not state.pinned_clean:
        return
    page_indices = sorted(state.pinned_clean, reverse=True)
    if min_free_blocks <= 0:
        self._unpin_pages(request_id, state, page_indices)
        return
    shortfall = min_free_blocks - self.gpu_pool.get_num_free_blocks()
    released: list[int] = []
    for page_idx, blocks in self._iter_unpinnable_pages(request_id, state, page_indices):
        released.append(page_idx)
        shortfall -= len(blocks)
        if shortfall <= 0:
            break
    self._unpin_pages(request_id, state, released)


@functools.wraps(HiSparseCoordinator._complete_host_writes)
def _complete_host_writes(self: HiSparseCoordinator) -> None:
    """Core's completion of Host writes; completed restores keep their pages above the pin line."""
    completed = [
        pending
        for pending in self.pending_spills.values()
        if pending.enqueue_applied
        and pending.expected_worker_completions
        and pending.worker_completions >= pending.expected_worker_completions
    ]
    completed_request_ids: dict[str, None] = {}
    clean_runs: list[tuple[str, list[int]]] = []
    restored_pages: dict[str, list[int]] = {}
    for pending in completed:
        self.pending_spills.pop(pending.transfer_id, None)
        request_id, page_idx = pending.page
        pending.request_state.pending_pages.pop(page_idx, None)
        if self.request_states.get(request_id) is pending.request_state:
            if not pending.restore:
                pending.request_state.valid_pages.add(page_idx)
            completed_request_ids[request_id] = None
            if page_idx in pending.request_state.valid_pages:
                pending.request_state.pinned_clean.add(page_idx)
                if clean_runs and clean_runs[-1][0] == request_id:
                    clean_runs[-1][1].append(page_idx)
                else:
                    clean_runs.append((request_id, [page_idx]))
                if pending.restore:
                    self._record_copy(request_id, page_idx, pending.host_block)
                    restored_pages.setdefault(request_id, []).append(page_idx)
        elif pending.request_state.publication is not None:
            if not pending.restore:
                pending.request_state.valid_pages.add(page_idx)
            self._publish_detached_blocks(pending.request_state)
        assert self.host_manager is not None
        self.host_manager.block_pool.free_blocks([pending.host_block])
    pin_min_free_blocks = getattr(self, _PIN_MIN_FREE_BLOCKS, 0)
    for request_id, pages in clean_runs:
        if self._can_read_from_host(request_id):
            if pin_min_free_blocks and self.gpu_pool.get_num_free_blocks() >= pin_min_free_blocks:
                # The pool has room for imports: the request keeps the pages it
                # received from Host, like the pages of any resident request.
                kept = set(restored_pages.get(request_id, ()))
                if kept:
                    pages = [page_idx for page_idx in pages if page_idx not in kept]
                    if not pages:
                        continue
            self._unpin_pages(request_id, self.request_states[request_id], pages)
    for request_id in completed_request_ids:
        state = self.request_states[request_id]
        while state.ready_prefix_pages in state.valid_pages:
            state.ready_prefix_pages += 1
        self._publish_host_blocks_if_ready(request_id)


_ORIGINAL_INIT = HiSparseCoordinator.__init__
_ORIGINAL_UPDATE_RESIDENCY = HiSparseCoordinator.update_residency
_ORIGINAL_UNPIN_CLEAN_PAGES = HiSparseCoordinator._unpin_clean_pages
_ORIGINAL_COMPLETE_HOST_WRITES = HiSparseCoordinator._complete_host_writes


def _install(name: str, replacement: Any, original: Any, anchors: tuple[str, ...]) -> None:
    if getattr(original, _PATCH_APPLIED, False):
        return
    if not _upstream_unchanged(original, anchors):
        logger.warning(
            "vllm_ascend: HiSparseCoordinator.%s is not patched because its Core "
            "version changed; update patch_hisparse_watermarks.py.",
            name,
        )
        return
    setattr(replacement, _PATCH_APPLIED, True)
    setattr(HiSparseCoordinator, name, replacement)


# The pin watermark needs both residency methods; the transition watermark
# only needs the constructor.
_install("_complete_host_writes", _complete_host_writes, _ORIGINAL_COMPLETE_HOST_WRITES, _COMPLETE_ANCHORS)
_install("update_residency", update_residency, _ORIGINAL_UPDATE_RESIDENCY, _RESIDENCY_ANCHORS)
_install("_unpin_clean_pages", _unpin_clean_pages, _ORIGINAL_UNPIN_CLEAN_PAGES, _UNPIN_ANCHORS)
if getattr(HiSparseCoordinator.update_residency, _PATCH_APPLIED, False) and getattr(
    HiSparseCoordinator._unpin_clean_pages, _PATCH_APPLIED, False
):
    _install("__init__", __init__, _ORIGINAL_INIT, _INIT_ANCHORS)
