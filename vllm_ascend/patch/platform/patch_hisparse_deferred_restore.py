# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Restore the bulk pages of a long HiSparse import while the request decodes.

Core restores an imported request before its first decode step: every bulk
page is copied into a new resident page, and the request waits for the copy.
An import of at least VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE bulk pages is
instead restored on a side stream (off by default). The scheduler keeps the
new GPU pages of the bulk unbound and asks for a hot region, so the request
reads these pages from the Host rows meanwhile; the worker copies them after
the work already queued on the compute stream and reports completion through
the regular event path, and the scheduler binds the pages when every rank has
reported it. The last page of the import stays in the Host rows, as in Core.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import itertools
import sys
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.v1.hisparse import types as hisparse_types

from vllm_ascend import envs

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator
    from vllm.v1.hisparse.types import SparseKVPageTransfer


# Per request id, the pages of each request state whose restore copy is in
# flight. Their residency rows stay null (the request reads them from Host)
# until the copy is complete. Entries live until their last copy completes.
_INFLIGHT_RESTORE = "_ascend_inflight_restore"
# Side stream of a worker for its deferred restore copies.
_RESTORE_STREAM = "_ascend_restore_stream"
_TRANSFER_FIELDS = ("transfer_id", "host_block_id", "resident_block_ids", "restore")
_PATCH_APPLIED = "_ascend_deferred_restore_applied"

_IMPORT_ANCHORS = (
    "self._adopt_pending_copies(request_id, state)",
    "tail_page = (num_computed_tokens - 1) // block_size",
    "self._plan_page_transfers(",
)
_PROMOTE_ANCHORS = (
    "def _promote_imported_pages(self, request_id: str, num_pages: int) -> list[int]:",
    "blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)",
    "manager.adopt_resident_pages(",
    "state.stale_pages.update(",
)
_PLAN_ANCHORS = (
    "for manager in self.resident_managers",
    "plan = SparseKVPageTransfer(",
    "state.pending_pages[page_idx] = spill_id",
    "self.gpu_pool.touch(pinned_blocks)",
)
_COMPLETE_ANCHORS = (
    "pending.request_state.pending_pages.pop(page_idx, None)",
    "self._publish_detached_blocks(pending.request_state)",
    "self.host_manager.block_pool.free_blocks([pending.host_block])",
)
# The worker wrapper runs Core's copy inside a stream context, which moves the
# completion with it only because Core records it on the current stream.
_WORKER_ANCHORS = (
    "stream = torch.accelerator.current_stream()",
    "completion_event.record(stream)",
    "self._record_transfer_completion(transfers, stream=stream)",
)


def _inflight(
    self: HiSparseCoordinator, request_id: str, state: Any, *, create: bool
) -> dict[int, tuple[KVCacheBlock, ...]]:
    """Pages of one request state whose restore copy is in flight."""
    table: dict[str, list[tuple[Any, dict[int, tuple[KVCacheBlock, ...]]]]] | None = getattr(
        self, _INFLIGHT_RESTORE, None
    )
    if table is None:
        if not create:
            return {}
        table = {}
        setattr(self, _INFLIGHT_RESTORE, table)
    for entry in table.get(request_id, ()):
        if entry[0] is state:
            return entry[1]
    if not create:
        return {}
    pages: dict[int, tuple[KVCacheBlock, ...]] = {}
    table.setdefault(request_id, []).append((state, pages))
    return pages


def _release_inflight(self: HiSparseCoordinator, request_id: str, state: Any, page_idx: int) -> Any:
    """Forget the pages kept for one page of a request state; drop empty entries."""
    table: dict[str, list[tuple[Any, dict[int, Any]]]] | None = getattr(self, _INFLIGHT_RESTORE, None)
    if table is None:
        return None
    for entry in table.get(request_id, ()):
        if entry[0] is not state:
            continue
        kept = entry[1].pop(page_idx, None)
        if not entry[1]:
            table[request_id].remove(entry)
            if not table[request_id]:
                del table[request_id]
        return kept
    return None


def _cap_import_hot_pages(
    self: HiSparseCoordinator,
    pages: list[int],
) -> list[int]:
    """Cap the bulk pages an import promotes to the device (hot-set policy).

    ``VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES`` caps the promotion: -1 keeps Core's
    spare-truncated list, 0 keeps only the writable tail page (which
    ``complete_host_import`` adds separately), and a positive N keeps the first N
    bulk pages. Capping the cold prefix avoids spending the free pool on pages a
    short-lived request never re-reads; the residency-heal pass restores the rest
    once the pool frees up.
    """
    cap = envs.VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES
    if cap < 0:
        return pages
    return pages[:cap]


def complete_host_import(
    self: HiSparseCoordinator, request_id: str, num_computed_tokens: int, *, restore: bool = True
) -> None:
    """Core's rule, with the bulk of a long import restored behind the decode."""
    if not self.resident_managers:
        return
    block_size = self.resident_managers[0].block_size
    num_pages = num_computed_tokens // block_size
    state = self._get_request_state(request_id)
    state.valid_pages = set(range(num_pages))
    state.ready_prefix_pages = num_pages
    if not restore:
        # Publish the host prefix after cancellation, but skip these pages
        # when indexing GPU copies: their landing blocks were never filled.
        state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_pages)
    elif num_computed_tokens:
        # A local prefix hit's surviving GPU copies cost no copy, so adopt
        # them before promoting the rest.
        self._adopt_pending_copies(request_id, state)
        tail_page = (num_computed_tokens - 1) // block_size
        min_pages = envs.VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE
        defer = min_pages > 0 and tail_page >= min_pages
        if defer:
            # The request reads the bulk from Host while it is being copied.
            for manager in self.hot_managers:
                manager.require_hot(request_id)
        pages = (tail_page, *self._promote_imported_pages(request_id, tail_page, defer=defer))
        self._plan_page_transfers(request_id, pages, budget=len(pages), restore=True)
    self._publish_host_blocks_if_ready(request_id)


def _promote_imported_pages(
    self: HiSparseCoordinator, request_id: str, num_pages: int, *, defer: bool = False, apply_cap: bool = True
) -> list[int]:
    """Core's rule; a deferred promotion keeps its GPU pages unbound.

    ``apply_cap`` applies the import hot-set cap (``VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES``).
    The import path caps the bulk it promotes; the residency-heal pass restores an
    already-imported context and must bypass that import-time cap, else a zero cap
    would silently disable healing.
    """
    assert self.host_manager is not None
    num_managers = len(self.resident_managers)
    spare = self.gpu_pool.get_num_free_blocks() - self.transition_watermark
    host_blocks = self.host_manager.req_to_blocks[request_id]
    num_pages = min(num_pages, len(host_blocks), self._num_resident_pages(request_id))
    state = self._get_request_state(request_id)
    candidates = [
        page_idx
        for page_idx in range(num_pages)
        if not host_blocks[page_idx].is_null and page_idx not in state.pending_pages
    ]
    columns = [manager.get_residency_pages(request_id, candidates) for manager in self.resident_managers]
    pages = [page_idx for page_idx, blocks in zip(candidates, zip(*columns)) if all(block.is_null for block in blocks)][
        : max(spare, 0) // num_managers
    ]
    if apply_cap:
        pages = _cap_import_hot_pages(self, pages)
    if not pages:
        return []
    blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)
    if defer:
        # Keep the pages unbound until the copy is complete.
        inflight = _inflight(self, request_id, state, create=True)
        for index, page_idx in enumerate(pages):
            inflight[page_idx] = tuple(blocks[slot::num_managers][index] for slot in range(num_managers))
        return pages
    for slot, manager in enumerate(self.resident_managers):
        adopted = manager.adopt_resident_pages(request_id, pages, blocks[slot::num_managers])
        assert len(adopted) == len(pages), f"Cannot promote pages of {request_id}"
    state.stale_pages.update(page_idx for page_idx in pages if page_idx < state.synced_pages)
    return pages


def _plan_page_transfers(
    self: HiSparseCoordinator,
    request_id: str,
    page_indices: Iterable[int],
    budget: int,
    *,
    restore: bool = False,
) -> None:
    """Core's rule; a page in flight restores into the GPU pages kept for it."""
    assert self.host_manager is not None
    host_blocks = self.host_manager.req_to_blocks.get(request_id)
    if host_blocks is None:
        return
    state = self._get_request_state(request_id)
    inflight = _inflight(self, request_id, state, create=False)
    num_pages = min(len(host_blocks), self._num_resident_pages(request_id))
    candidates = (
        page_idx
        for page_idx in page_indices
        if page_idx < num_pages and page_idx not in state.pending_pages and not host_blocks[page_idx].is_null
    )
    pinned_host_blocks: list[KVCacheBlock] = []
    pinned_blocks: list[KVCacheBlock] = []
    from vllm.v1.hisparse import coordinator as core_coordinator

    # Core's private class is taken from the module that defines the patched class: the class of
    # the instance may be a subclass that another patch installed in a module of its own.
    pending_spill = core_coordinator._PendingSpill
    while budget > 0 and (pages := list(itertools.islice(candidates, budget))):
        columns = [manager.get_residency_pages(request_id, pages) for manager in self.resident_managers]
        for index, page_idx in enumerate(pages):
            kept = inflight.get(page_idx)
            if kept is not None:
                for slot, block in enumerate(kept):
                    columns[slot][index] = block
        for page_idx, blocks in zip(pages, zip(*columns)):
            if any(block.is_null for block in blocks):
                continue
            host_block = host_blocks[page_idx]
            budget -= 1
            pinned_host_blocks.append(host_block)
            pinned_blocks.extend(blocks)
            spill_id = self.next_spill_id
            self.next_spill_id += 1
            plan = hisparse_types.SparseKVPageTransfer(
                transfer_id=spill_id,
                host_block_id=host_block.block_id,
                resident_block_ids=tuple(block.block_id for block in blocks),
                restore=restore,
                deferred=page_idx in inflight,
            )
            self.pending_spills[spill_id] = pending_spill(
                transfer_id=spill_id,
                page=(request_id, page_idx),
                request_state=state,
                host_block=host_block,
                resident_blocks=blocks,
                restore=restore,
            )
            state.pending_pages[page_idx] = spill_id
            self.spills_to_send.append(plan)
    if pinned_blocks:
        self.host_manager.block_pool.touch(pinned_host_blocks)
        self.gpu_pool.touch(pinned_blocks)


def _complete_host_writes(self: HiSparseCoordinator) -> None:
    """Core's rule; a completed deferred restore binds the page or frees it."""
    completed = [
        pending
        for pending in self.pending_spills.values()
        if pending.enqueue_applied
        and pending.expected_worker_completions
        and pending.worker_completions >= pending.expected_worker_completions
    ]
    completed_request_ids: dict[str, None] = {}
    clean_runs: list[tuple[str, list[int]]] = []
    for pending in completed:
        self.pending_spills.pop(pending.transfer_id, None)
        request_id, page_idx = pending.page
        pending.request_state.pending_pages.pop(page_idx, None)
        kept = _release_inflight(self, request_id, pending.request_state, page_idx)
        if kept is not None:
            if self.request_states.get(request_id) is pending.request_state:
                for slot, block in enumerate(kept):
                    adopted = self.resident_managers[slot].adopt_resident_pages(request_id, (page_idx,), (block,))
                    if not adopted:
                        self.gpu_pool.unpin_blocks([block], self._reuse_watcher)
                # The worker lacks the resident block of the page until its
                # next residency update.
                pending.request_state.stale_pages.add(page_idx)
                self._resident_requests.discard(request_id)
            else:
                self.gpu_pool.unpin_blocks(list(kept), self._reuse_watcher)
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
        elif pending.request_state.publication is not None:
            if not pending.restore:
                pending.request_state.valid_pages.add(page_idx)
            self._publish_detached_blocks(pending.request_state)
        assert self.host_manager is not None
        self.host_manager.block_pool.free_blocks([pending.host_block])
    for request_id, pages in clean_runs:
        if self._can_read_from_host(request_id):
            self._unpin_pages(request_id, self.request_states[request_id], pages)
    for request_id in completed_request_ids:
        state = self.request_states[request_id]
        while state.ready_prefix_pages in state.valid_pages:
            state.ready_prefix_pages += 1
        self._publish_host_blocks_if_ready(request_id)


def _make_restore_pages(original: Any) -> Any:
    """Core's restore, with the deferred part issued on a side stream."""

    @functools.wraps(original)
    def _restore_pages(self: HiSparseConnectorWorker, transfers: list[SparseKVPageTransfer]) -> None:
        deferred = [transfer for transfer in transfers if transfer.deferred]
        if not deferred:
            original(self, transfers)
            return
        side_stream: torch.npu.Stream | None = getattr(self, _RESTORE_STREAM, None)
        if side_stream is None:
            side_stream = torch.npu.Stream()
            setattr(self, _RESTORE_STREAM, side_stream)
        # Start after the work already queued on the compute stream: a reused
        # destination block may still be read by the previous step.
        side_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(side_stream):
            original(self, deferred)
        original(self, [transfer for transfer in transfers if not transfer.deferred])

    return _restore_pages


def _extend_page_transfer() -> None:
    """Give Core's page transfer a ``deferred`` flag.

    The flag travels with the connector command from the scheduler to the
    worker, so it has to be a field of the type Core names there; an instance
    of a subclass would lose the field where the command is serialised by
    that type.
    """
    original = hisparse_types.SparseKVPageTransfer
    names = tuple(field.name for field in dataclasses.fields(original))
    if "deferred" in names:
        return
    if names != _TRANSFER_FIELDS:
        _refuse("SparseKVPageTransfer")
        return
    extended = dataclasses.make_dataclass(
        original.__name__,
        [
            ("transfer_id", int),
            ("host_block_id", int),
            ("resident_block_ids", tuple[int, ...]),
            ("restore", bool, dataclasses.field(default=False)),
            ("deferred", bool, dataclasses.field(default=False)),
        ],
        frozen=True,
        slots=True,
        namespace={"__doc__": original.__doc__},
    )
    # Instances must stay picklable as Core's type: the command that carries
    # them may be serialised by type name.
    extended.__module__ = original.__module__
    extended.__qualname__ = original.__qualname__
    hisparse_types.SparseKVPageTransfer = extended
    for module in list(sys.modules.values()):
        if getattr(module, "SparseKVPageTransfer", None) is original:
            module.SparseKVPageTransfer = extended


def _refuse(name: str) -> None:
    logger.warning(
        "vllm_ascend: HiSparse %s is not patched for the deferred restore because its Core version changed; "
        "update patch_hisparse_deferred_restore.py.",
        name,
    )


def _matches(owner: type, name: str, anchors: tuple[str, ...]) -> bool:
    """Whether the installed method still carries the lines the copies wrap."""
    try:
        source = inspect.getsource(getattr(owner, name))
    except (OSError, TypeError):
        source = ""
    return all(anchor in source for anchor in anchors)


def _apply_patch() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker
    from vllm.v1.hisparse import coordinator

    coordinator_class = coordinator.HiSparseCoordinator
    if getattr(coordinator_class.complete_host_import, _PATCH_APPLIED, False):
        return
    # All or nothing: a page kept unbound by one method must be planned,
    # bound and released by the others.
    wrapped = (
        ("_plan_page_transfers", _PLAN_ANCHORS),
        ("_complete_host_writes", _COMPLETE_ANCHORS),
        ("_promote_imported_pages", _PROMOTE_ANCHORS),
        ("complete_host_import", _IMPORT_ANCHORS),
    )
    worker_class = worker.HiSparseConnectorWorker
    checked = [(coordinator_class, name, anchors) for name, anchors in wrapped]
    checked.append((worker_class, "_restore_pages", _WORKER_ANCHORS))
    changed = [f"{owner.__name__}.{name}" for owner, name, anchors in checked if not _matches(owner, name, anchors)]
    if changed:
        _refuse(", ".join(changed))
        return
    _extend_page_transfer()
    coordinator_class._plan_page_transfers = _plan_page_transfers
    coordinator_class._complete_host_writes = _complete_host_writes
    coordinator_class._promote_imported_pages = _promote_imported_pages
    coordinator_class.complete_host_import = complete_host_import
    setattr(complete_host_import, _PATCH_APPLIED, True)
    worker_class._restore_pages = _make_restore_pages(worker_class._restore_pages)


_apply_patch()
