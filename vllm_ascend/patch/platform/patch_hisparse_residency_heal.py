# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Heal a truncated HiSparse import once the device pool frees up.

Core promotes the bulk pages of an import exactly once, in
``complete_host_import``, and truncates the promotion to the spare pool above the
transition watermark. A burst of long imports arriving while the pool is busy
therefore leaves most of each context on Host, and those requests keep running
the row-fetch decode graph even after the burst subsides and the pool frees up:
there is no path that revisits them.

``VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL`` (off by default) adds one healing pass per
scheduler step, after the normal per-request residency policy. It picks the
Host-readable request with the most pages still on Host and, only when the spare
pool can make its *whole* remaining context resident, restores those pages through
the regular promotion and page-transfer path. One request is healed per step and
only when full residency is feasible, so healing makes monotonic progress toward
full residency instead of jittering half-resident, and never steals pages from a
pinned request. A request with more null pages than the per-step cap is restored
over consecutive steps.

Healing requires the pin watermark to be positive (the watermarks patch), so the
pages it allocates cannot reuse pages the residency policy unpinned.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

from vllm.logger import logger
from vllm.v1.hisparse.coordinator import HiSparseCoordinator

from vllm_ascend import envs

# Lines of the Core method that the wrapper below is derived from.
_ADVANCE_ANCHORS = ("self.update_residency(request_id)",)
_PATCH_APPLIED = "_ascend_residency_heal_applied"
# The watermarks patch stores the pin watermark under this attribute.
_PIN_MIN_FREE_BLOCKS = "_ascend_pin_min_free_blocks"


def _upstream_unchanged(function: Any, anchors: tuple[str, ...]) -> bool:
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        # Without source access the patch cannot be checked; keep the behaviour
        # validated on the supported vLLM version.
        return True
    return all(anchor in source for anchor in anchors)


def _null_bulk_pages(coordinator: HiSparseCoordinator, request_id: str) -> int:
    """Count the Host pages of a request that have no device copy yet.

    Mirrors the candidate selection of ``_promote_imported_pages``: a page counts
    when its Host block is present, it is not already pending a copy, and every
    resident manager still reads it from Host (its residency row is null).
    """
    host_blocks = coordinator.host_manager.req_to_blocks.get(request_id)
    if host_blocks is None:
        return 0
    num_pages = min(len(host_blocks), coordinator._num_resident_pages(request_id))
    state = coordinator._get_request_state(request_id)
    candidates = [
        page_idx
        for page_idx in range(num_pages)
        if not host_blocks[page_idx].is_null and page_idx not in state.pending_pages
    ]
    if not candidates:
        return 0
    columns = [manager.get_residency_pages(request_id, candidates) for manager in coordinator.resident_managers]
    return sum(1 for blocks in zip(*columns) if all(block.is_null for block in blocks))


def _heal_one(coordinator: HiSparseCoordinator) -> None:
    """Restore the most-truncated Host-readable request iff its whole context can become resident."""
    if not coordinator.resident_managers or coordinator.host_manager is None:
        return
    # The retention side must be fixed (pin watermark > 0), else healing could
    # allocate pages the residency policy unpinned from another running request.
    if getattr(coordinator, _PIN_MIN_FREE_BLOCKS, 0) <= 0:
        return
    num_managers = len(coordinator.resident_managers)
    free = coordinator.gpu_pool.get_num_free_blocks()
    spare = free - coordinator.transition_watermark
    if spare <= 0:
        return
    best_rid, best_null = None, 0
    for request_id in list(coordinator.host_manager.req_to_blocks):
        if not coordinator._can_read_from_host(request_id):
            continue
        null_count = _null_bulk_pages(coordinator, request_id)
        if null_count > best_null:
            best_rid, best_null = request_id, null_count
    if best_rid is None or best_null <= 0:
        return
    # Full-residency gate: only heal when the whole remaining context fits, so a
    # request leaves the row-fetch graph for good instead of jittering half-resident.
    if spare < best_null * num_managers:
        return
    budget = min(best_null, max(1, envs.VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL_MAX_PAGES))
    block_size = coordinator.resident_managers[0].block_size
    tail_page = max(0, (coordinator._num_resident_pages(best_rid) * block_size - 1) // block_size)
    # Bound the per-step copy by temporarily raising the watermark so the promotion's
    # spare yields at most `budget` pages; the scheduler is single-threaded.
    saved_watermark = coordinator.transition_watermark
    coordinator.transition_watermark = max(saved_watermark, free - budget * num_managers)
    try:
        promote = coordinator._promote_imported_pages
        # Bypass the import hot-set cap: healing restores an already-imported
        # context, so a zero import cap must not silently disable it. Core's
        # promotion (when the deferred-restore patch is absent) has no apply_cap.
        if "apply_cap" in inspect.signature(promote).parameters:
            pages = promote(best_rid, tail_page, apply_cap=False)
        else:
            pages = promote(best_rid, tail_page)
        if pages:
            coordinator._plan_page_transfers(best_rid, pages, budget=len(pages), restore=True)
    finally:
        coordinator.transition_watermark = saved_watermark


_ORIGINAL_ADVANCE_SCHEDULED = HiSparseCoordinator.advance_scheduled


@functools.wraps(HiSparseCoordinator.advance_scheduled)
def advance_scheduled(self: HiSparseCoordinator, requests: Any, *args: Any, **kwargs: Any) -> Any:
    """Core's per-step residency work, followed by one best-effort healing pass."""
    result = _ORIGINAL_ADVANCE_SCHEDULED(self, requests, *args, **kwargs)
    if envs.VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL:
        try:
            _heal_one(self)
        except Exception:  # noqa: BLE001 - healing is an optimization; never break the scheduler step
            logger.warning("vllm_ascend: HiSparse residency healing pass failed", exc_info=True)
    return result


def _install() -> None:
    original = _ORIGINAL_ADVANCE_SCHEDULED
    if getattr(original, _PATCH_APPLIED, False):
        return
    if not _upstream_unchanged(original, _ADVANCE_ANCHORS):
        logger.warning(
            "vllm_ascend: HiSparseCoordinator.advance_scheduled is not patched because its Core "
            "version changed; update patch_hisparse_residency_heal.py."
        )
        return
    setattr(advance_scheduled, _PATCH_APPLIED, True)
    HiSparseCoordinator.advance_scheduled = advance_scheduled


_install()
