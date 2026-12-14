# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch CPU bookkeeping for the 0.34 HiSparse import backport.

Adapted from vllm/v1/hisparse/coordinator.py. Keep the same block order as
Core so that batching does not change which cached page is recycled next.
"""

from types import MethodType

from vllm.v1.hisparse.coordinator import HiSparseCoordinator
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES


def bind_residency_batches(coordinator: HiSparseCoordinator) -> None:
    """Only batch managers sharing a pool and the same reuse callback."""
    pool = getattr(coordinator, "gpu_pool", None)
    if pool is None or not coordinator.resident_managers:
        return
    if any(getattr(manager, "block_pool", None) is not pool for manager in coordinator.resident_managers):
        return
    coordinator._adopt_copies = MethodType(_adopt_copies, coordinator)
    coordinator._unpin_clean_pages = MethodType(_unpin_clean_pages, coordinator)
    coordinator.free = MethodType(_free, coordinator)


def _adopt_copies(self, request_id: str, state, host_blocks) -> None:
    if not self.copies:
        return
    # A row is the base block table plus sparse residency changes. Only
    # touch slots that were actually null, including previously dropped ones.
    rows = [
        (m.req_to_blocks.get(request_id, ()), m.residency_changes.setdefault(request_id, {}))
        for m in self.resident_managers
    ]
    touched = []
    for idx, host in enumerate(host_blocks):
        if host.is_null or host.block_hash is None:
            continue
        blocks = self.copies.get(host.block_hash)
        if blocks is None:
            continue
        before = len(touched)
        for (row, changes), block in zip(rows, blocks):
            if idx < len(row) and changes.get(idx, row[idx]).is_null:
                changes[idx] = block
                touched.append(block)
        if len(touched) != before:
            state.pinned_clean.add(idx)
            if idx < state.synced_pages:
                state.stale_pages.add(idx)
    if touched:
        self.gpu_pool.touch(touched)


def _unpin_clean_pages(self, request_id: str, state) -> None:
    # Steady-state decode usually seals at most one page.
    if len(state.pinned_clean) < 2:
        return HiSparseCoordinator._unpin_clean_pages(self, request_id, state)
    rows = [
        (m.req_to_blocks.get(request_id, ()), m.residency_changes.get(request_id, {})) for m in self.resident_managers
    ]
    limit = min(len(row) for row, _ in rows) - ACTIVE_TAIL_PAGES
    released = []
    for idx in sorted(state.pinned_clean, reverse=True):
        if idx >= limit or idx in state.pending_pages or idx not in state.valid_pages:
            continue
        blocks = [changes.get(idx, row[idx]) for row, changes in rows]
        if any(block.is_null for block in blocks):
            continue
        owner = (request_id, idx)
        for block in blocks:
            owners = self._owners.get(block.block_id)
            if owners is None:
                self._owners[block.block_id] = {owner}
            else:
                owners.add(owner)
        released.extend(blocks)
        state.pinned_clean.remove(idx)
        state.unpinned_pages.add(idx)
    if released:
        self.gpu_pool.unpin_blocks(released, self._on_block_reused)


def _free(self, request_id: str) -> None:
    state = self.request_states.get(request_id)
    # Leave outstanding publication leases and cancellation to Core.
    if state is None or state.publication is not None:
        return HiSparseCoordinator.free(self, request_id)
    self._resident_requests.discard(request_id)
    self._pending_imports.pop(request_id, None)
    self._import_pages.pop(request_id, None)
    self._set_import_reservation(request_id, 0)
    del self.request_states[request_id]
    for manager in self.resident_managers:
        blocks = manager.get_residency_row(request_id)
        changes = manager.residency_changes.setdefault(request_id, {})
        released = []
        # Free is manager-major, unlike the page-major unpin above.
        for idx in reversed(range(len(blocks))):
            block = blocks[idx]
            if block.is_null:
                continue
            if idx in state.unpinned_pages:
                owners = self._owners.get(block.block_id)
                if owners is not None:
                    owners.discard((request_id, idx))
            elif idx in state.valid_pages and idx not in state.pending_pages:
                released.append(block)
            else:
                continue
            changes[idx] = self.gpu_pool.null_block
        if released:
            self.gpu_pool.unpin_blocks(released, self._on_block_reused)
