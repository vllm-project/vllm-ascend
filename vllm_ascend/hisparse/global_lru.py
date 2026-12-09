# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GlobalHotPlan:
    slots: torch.Tensor
    misses: torch.Tensor
    overflow: torch.Tensor
    next_keys: torch.Tensor
    next_lru: torch.Tensor


def plan_global_hot(
    selected: torch.Tensor,
    keys: torch.Tensor,
    lru: torch.Tensor,
    protected: torch.Tensor,
) -> GlobalHotPlan:
    """Plan one batch against a flat device-local Hot pool.

    Keys identify a layer and a committed source row, including its generation.
    Use -1 for a padded selection or an empty slot. Pass a nonempty, flattened
    selection and a positive-capacity pool. The LRU is a slot permutation from
    oldest to newest. Mark slots needed by earlier pending plans as protected.

    The first selection of a key determines its recency within this plan. Its
    slot and optional refill are shared by duplicate selections. On overflow
    the proposed state is unchanged and all selections are masked. The caller
    publishes the proposed state in fill order and keeps slots protected until
    the attention reads that use them retire.
    """
    capacity = keys.numel()
    count = selected.numel()
    device = keys.device

    sorted_keys, key_slots = keys.sort()
    lookup = torch.searchsorted(sorted_keys, selected).clamp_max(capacity - 1)
    hit_slots = key_slots[lookup]
    valid = selected >= 0
    hits = valid & (sorted_keys[lookup] == selected)

    sorted_selected, order = selected.sort(stable=True)
    first = torch.ones_like(sorted_selected, dtype=torch.bool)
    first[1:] = sorted_selected[1:] != sorted_selected[:-1]
    sorted_positions = torch.arange(count, device=device)
    group_start = torch.where(first, sorted_positions, 0).cummax(0).values
    representative = torch.empty_like(order).scatter_(0, order, order[group_start])
    positions = torch.arange(count, device=device)
    unique = valid & (representative == positions)
    missing = unique & ~hits

    selected_lookup = torch.searchsorted(sorted_selected, keys).clamp_max(count - 1)
    selected_in_pool = (keys >= 0) & (sorted_selected[selected_lookup] == keys)
    evictable = ~(selected_in_pool | protected)
    # Stable partition of the LRU, with unused slots before valid victims.
    priority = torch.where(evictable[lru], (keys[lru] >= 0).to(torch.int32), 2)
    victims = lru[priority.argsort(stable=True)]
    miss_rank = missing.to(torch.int64).cumsum(0) - 1
    overflow = missing.sum() > evictable.sum()
    miss_slots = victims[miss_rank.clamp(0, capacity - 1)]
    slots = torch.where(hits, hit_slots, miss_slots)[representative]
    slots = slots.masked_fill(~valid | overflow, -1)
    misses = missing & ~overflow

    # Every valid update has a unique slot. Give masked entries distinct scratch
    # slots too, so plain scatter needs no atomic reduction or dynamic shape.
    scratch_slots = capacity + positions
    scratch = keys.new_zeros(count)
    updates = torch.where(misses, slots, scratch_slots)
    proposed_keys = torch.cat((keys, scratch)).scatter_(0, updates, selected)
    old_rank = torch.empty_like(lru).scatter_(0, lru, torch.arange(capacity, device=device))
    touched = torch.where(unique & ~overflow, slots, scratch_slots)
    recency = torch.cat((old_rank, scratch)).scatter_(0, touched, scratch_slots)
    return GlobalHotPlan(slots, misses, overflow, proposed_keys[:capacity], recency[:capacity].argsort())


# One SFA invocation consumes its slots before the next plan can evict them.
_MAX_QUERY_CHUNK = 8
_POOL_BLOCK_SIZE = 128


class GlobalHotPool:
    """One pool on the model execution stream, including during ACLGraph replay.

    Each chunk's attention consumes its slots before the next chunk plans.
    The connector invalidates recycled pages on the model stream before forward.
    """

    def __init__(self, capacity: int, topk: int, row_width: int, dtype: torch.dtype, device: torch.device):
        if capacity < topk:
            raise ValueError("global_hot_pool_rows must cover at least one query's Top-K")
        self.capacity = capacity
        self.query_chunk = min(capacity // topk, _MAX_QUERY_CHUNK)
        self.topk = topk
        self.resident_start = self._round_up(capacity)
        rows = self.resident_start + self._round_up(self.query_chunk * topk)
        if rows >= 2**31:
            raise ValueError("Global HiSparse Hot and staging row IDs must fit int32")
        self.storage = torch.empty((rows, row_width), dtype=dtype, device=device)
        self.cache = self.storage.view(-1, _POOL_BLOCK_SIZE, row_width)
        self.keys = torch.full((capacity,), -1, device=device, dtype=torch.int64)
        self.initial_lru = torch.arange(capacity, device=device)
        self.lru = self.initial_lru.clone()
        self.protected = torch.zeros(capacity, device=device, dtype=torch.bool)

    @staticmethod
    def _round_up(rows: int) -> int:
        return (rows + _POOL_BLOCK_SIZE - 1) // _POOL_BLOCK_SIZE * _POOL_BLOCK_SIZE

    def reset(self) -> None:
        self.keys.fill_(-1)
        self.lru.copy_(self.initial_lru)

    def invalidate(self, recycled: torch.Tensor, host_rows: int, block_size: int) -> None:
        if recycled.numel() == 0:
            return
        blocks = self.keys.remainder(host_rows) // block_size
        sorted_recycled = recycled.sort().values
        index = torch.searchsorted(sorted_recycled, blocks).clamp_max(recycled.numel() - 1)
        self.keys.masked_fill_(sorted_recycled[index] == blocks, -1)

    def resolve(
        self,
        handle,
        layer: int,
        request_ids: torch.Tensor,
        logical: torch.Tensor,
        seq_lens: torch.Tensor,
        gather_resident_rows,
        *,
        num_valid_rows: torch.Tensor,
        row_offset: int,
    ) -> torch.Tensor:
        runtime = handle.runtime
        source_table = handle.source_block_table
        resident_table = handle.block_table
        state_indices = runtime.request_state_indices
        assert source_table is not None and resident_table is not None and state_indices is not None
        assert handle.view is not None
        if logical.size(1) != self.topk or not 0 < logical.size(0) <= self.query_chunk:
            raise ValueError("Selection does not fit the global HiSparse query workspace")
        block_size = handle.view.block_size
        host_rows = runtime.host_cache.size(0)
        # The shape is baked into the graph; the valid-row count is updated
        # before each replay. Padding can carry a valid request ID.
        rows = torch.arange(row_offset, row_offset + logical.size(0), device=logical.device)
        logical = logical.masked_fill(rows[:, None] >= num_valid_rows, -1)
        source, resident = resolve_selected_rows(
            logical,
            request_ids,
            seq_lens,
            state_indices,
            source_table,
            resident_table,
            block_size,
        )
        keys = torch.where(source >= 0, source.to(torch.int64) + layer * host_rows, -1)
        plan = plan_global_hot(keys.flatten(), self.keys, self.lru, self.protected)
        hot_slots = plan.slots.reshape_as(logical).to(torch.int32)
        runtime.cache_ops.hisparse_gather_plan(
            runtime.host_cache,
            self.cache,
            source,
            hot_slots,
            plan.misses.reshape_as(logical),
        )
        gather_resident_rows(
            handle.view.cache,
            self.storage[self.resident_start : self.resident_start + logical.numel()],
            resident.flatten(),
        )
        resident_slots = torch.arange(
            self.resident_start,
            self.resident_start + logical.numel(),
            device=logical.device,
            dtype=torch.int32,
        ).reshape_as(logical)
        self.keys.copy_(plan.next_keys)
        self.lru.copy_(plan.next_lru)
        return torch.where(resident >= 0, resident_slots, hot_slots)


def resolve_selected_rows(
    logical: torch.Tensor,
    request_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    state_indices: torch.Tensor,
    source_table: torch.Tensor,
    resident_table: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate each selection to either a Host row or a Resident row."""
    req = request_ids.to(torch.int64)
    req_limit = min(seq_lens.numel(), state_indices.numel(), source_table.size(0))
    valid_req = (req >= 0) & (req < req_limit)
    req = req.clamp(0, req_limit - 1)
    state = state_indices[req].to(torch.int64)
    pages = logical.to(torch.int64) // block_size
    valid = (
        valid_req[:, None]
        & (state[:, None] >= 0)
        & (state[:, None] < resident_table.size(0))
        & (logical >= 0)
        & (logical < seq_lens.index_select(0, req)[:, None])
        & (pages < source_table.size(1))
        & (pages < resident_table.size(1))
    )
    pages = pages.clamp(0, min(source_table.size(1), resident_table.size(1)) - 1)
    offset = logical.remainder(block_size)
    host = source_table.index_select(0, req).gather(1, pages)
    resident = resident_table.index_select(0, state.clamp(0, resident_table.size(0) - 1)).gather(1, pages)
    host_rows = torch.where(valid & (resident <= 0) & (host > 0), host * block_size + offset, -1)
    resident_rows = torch.where(valid & (resident > 0), resident * block_size + offset, -1)
    return host_rows.to(torch.int32), resident_rows.to(torch.int32)
