#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""StateTier elastic recurrent-state pool and value-aware coupled eviction.

Implements StateTier ("Run Exact, Rest Compressed", arXiv:2612.07603):
- Active requests hold 1 exact FP32 running block per GDN group; PLE aliases
  GDN group 0's ``block_id`` on its private dense bank (0 extra pool blocks).
- Resting checkpoints pack ``slab_capacity`` (4 on Qwen4 TP=1/TP=2) INT8 states
  into dynamically borrowed multi-block slabs (``StateTierSlab``).
- Value-aware coupled eviction (log-damped GreedyDual-Size) atomically frees
  lowest-priority unpinned prefix-tree leaves and their exclusive QSA blocks.
"""

from __future__ import annotations

import heapq
import math
import weakref
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    KVCacheBlock,
    resolve_block_hashes,
)
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.request import Request

from vllm_ascend.ascend_config import is_statetier_enabled

__all__ = [
    "StateTierCheckpointUnit",
    "StateTierGDNManager",
    "StateTierPLEManager",
    "StateTierPool",
    "StateTierSlab",
    "is_statetier_enabled",
]


@dataclass
class StateTierSlab:
    """Dynamically borrowed group of ``num_gdn_groups`` blocks packing ``capacity`` checkpoints."""

    slab_id: int
    blocks: list[KVCacheBlock]
    capacity: int
    slots: list[StateTierCheckpointUnit | None] = field(default_factory=list)
    used_count: int = 0

    def __post_init__(self) -> None:
        if not self.slots:
            self.slots = [None] * self.capacity

    def alloc_sub_slot(self) -> int:
        try:
            return self.slots.index(None)
        except ValueError as exc:
            raise RuntimeError(f"StateTierSlab {self.slab_id} is full") from exc

    def bind_slot(self, sub_slot: int, unit: StateTierCheckpointUnit) -> None:
        assert self.slots[sub_slot] is None
        self.slots[sub_slot] = unit
        self.used_count += 1

    def release_slot(self, sub_slot: int) -> None:
        assert self.slots[sub_slot] is not None
        self.slots[sub_slot] = None
        self.used_count -= 1


@dataclass(slots=True, eq=False)
class StateTierCheckpointUnit:
    """Coupled resting checkpoint + exclusive QSA KV blocks in the prefix tree."""

    unit_id: int
    block_hash: BlockHash
    num_tokens: int
    slab: StateTierSlab
    sub_slot: int
    parent: StateTierCheckpointUnit | None
    exclusive_qsa_blocks: list[KVCacheBlock]
    delta_tokens: int
    l_acc: float
    children: set[StateTierCheckpointUnit] = field(default_factory=set)
    restore_count: int = 1
    pin_count: int = 0
    evicted: bool = False
    heap_version: int = 0

    def __post_init__(self) -> None:
        self.delta_tokens = max(1, self.delta_tokens)

    @property
    def is_evictable_leaf(self) -> bool:
        return not self.evicted and self.pin_count == 0 and not self.children

    def priority(self, state_block_cost: float) -> float:
        # Log-damped GreedyDual-Size: H(u) = L_acc(u) + (1 + log2(n(u))) * Delta(u) / b(u).
        footprint = max(float(len(self.exclusive_qsa_blocks)) + state_block_cost, 0.25)
        n_eff = 1.0 + math.log2(max(self.restore_count, 1))
        return self.l_acc + (n_eff * self.delta_tokens) / footprint


class StateTierPool:
    """Elastic pool managing N:1 packed INT8 resting checkpoints and coupled eviction."""

    def __init__(
        self,
        block_pool: BlockPool,
        num_gdn_groups: int,
        slab_capacity: int,
        block_size: int,
        hash_block_size: int,
    ) -> None:
        self.block_pool = block_pool
        self.num_gdn_groups = num_gdn_groups
        self.slab_capacity = slab_capacity
        self.block_size = block_size
        self.hash_block_size = hash_block_size
        self.state_block_cost = float(num_gdn_groups) / float(slab_capacity)

        self._next_slab_id = self._next_unit_id = 1
        self.slabs: dict[int, StateTierSlab] = {}
        self.partial_slabs: dict[int, StateTierSlab] = {}
        self.hash_to_unit: dict[BlockHash, StateTierCheckpointUnit] = {}
        self.qsa_blk_to_unit: dict[int, StateTierCheckpointUnit] = {}
        self.pinned_units: set[StateTierCheckpointUnit] = set()
        self.cached_this_step: set[BlockHash] = set()
        self.clock_L: float = 0.0
        self._evict_heap: list[tuple[float, int, int, StateTierCheckpointUnit]] = []
        self._in_eviction = False
        self._reclaimable_qsa_count = self._nonempty_slab_blocks = 0
        self.num_snapshots = self.num_restores = self.num_evictions = self.num_skipped_snapshots = 0

        # Weak ref avoids a reference cycle with BlockPool ref-count observers.
        block_pool._statetier_ref_pool = weakref.ref(self)  # type: ignore[attr-defined]
        logger.info(
            "StateTierPool initialized: num_gdn_groups=%d, slab_capacity=%d (%.2f blks/ckpt), block_size=%d",
            num_gdn_groups,
            slab_capacity,
            self.state_block_cost,
            block_size,
        )

    def new_step_starts(self) -> None:
        self.cached_this_step.clear()

    def has_hash(self, block_hash: BlockHash) -> bool:
        return block_hash in self.hash_to_unit

    def lookup(self, block_hash: BlockHash) -> StateTierCheckpointUnit | None:
        if block_hash in self.cached_this_step:
            return None
        return self.hash_to_unit.get(block_hash)

    def lookup_hit_length(
        self,
        block_hashes: BlockHashList,
        max_length: int,
        alignment_tokens: int = 1,
    ) -> int:
        max_blocks = max_length // self.block_size
        if max_blocks <= 0:
            return 0
        resolved = resolve_block_hashes(block_hashes, self.hash_block_size, self.block_size)
        align = max(1, alignment_tokens)
        for idx in range(min(max_blocks, len(resolved)) - 1, -1, -1):
            hit_len = (idx + 1) * self.block_size
            if hit_len % align == 0 and self.lookup(resolved[idx]) is not None:
                return hit_len
        return 0

    def pin_unit(self, unit: StateTierCheckpointUnit) -> None:
        unit.pin_count += 1
        if unit.pin_count == 1:
            self.pinned_units.add(unit)

    def unpin_unit(self, unit: StateTierCheckpointUnit) -> None:
        if unit.pin_count <= 0:
            return
        unit.pin_count -= 1
        if unit.pin_count == 0:
            self.pinned_units.discard(unit)
            if unit.is_evictable_leaf:
                self._push_leaf(unit)

    def on_hit(self, unit: StateTierCheckpointUnit) -> None:
        unit.restore_count += 1
        unit.l_acc = self.clock_L
        self.num_restores += 1
        if unit.is_evictable_leaf:
            self._push_leaf(unit)

    def _compact_evict_heap(self) -> None:
        self._evict_heap = [
            entry for entry in self._evict_heap if entry[3].is_evictable_leaf and entry[3].heap_version == entry[2]
        ]
        heapq.heapify(self._evict_heap)

    def _push_leaf(self, unit: StateTierCheckpointUnit) -> None:
        unit.heap_version += 1
        heapq.heappush(self._evict_heap, (unit.priority(self.state_block_cost), unit.unit_id, unit.heap_version, unit))
        if len(self._evict_heap) > max(64, 4 * len(self.hash_to_unit)):
            self._compact_evict_heap()

    def on_qsa_blocks_ref_delta(self, before: dict[int, tuple[KVCacheBlock, bool]]) -> None:
        """Update incremental reclaimable QSA counter after BlockPool ref_cnt mutations."""
        for blk, was_reclaimable in before.values():
            if blk.block_id in self.qsa_blk_to_unit:
                self._reclaimable_qsa_count += int(blk.ref_cnt == 1) - int(was_reclaimable)

    def _collect_protected_units(self) -> set[StateTierCheckpointUnit]:
        protected: set[StateTierCheckpointUnit] = set()
        for u in self.pinned_units:
            cur: StateTierCheckpointUnit | None = u
            while cur is not None and cur not in protected:
                protected.add(cur)
                cur = cur.parent
        return protected

    def num_evictable_blocks(self) -> int:
        """Physical pool blocks reclaimable from unpinned checkpoint units."""
        if not self.hash_to_unit:
            return 0
        if not self.pinned_units:
            return self._reclaimable_qsa_count + self._nonempty_slab_blocks
        protected = self._collect_protected_units()
        protected_qsa = sum(1 for u in protected for blk in u.exclusive_qsa_blocks if blk.ref_cnt == 1)
        protected_slab_blocks = sum(len(slab.blocks) for slab in {u.slab.slab_id: u.slab for u in protected}.values())
        return max(
            0,
            (self._reclaimable_qsa_count - protected_qsa) + (self._nonempty_slab_blocks - protected_slab_blocks),
        )

    def _pop_evictable_leaf(self) -> StateTierCheckpointUnit | None:
        while self._evict_heap:
            prio, _, ver, unit = heapq.heappop(self._evict_heap)
            if not unit.is_evictable_leaf or unit.heap_version != ver:
                continue
            self.clock_L = max(self.clock_L, prio)
            return unit
        return None

    def _evict_unit(self, unit: StateTierCheckpointUnit) -> int:
        assert unit.is_evictable_leaf
        unit.evicted = True
        self.num_evictions += 1
        self.hash_to_unit.pop(unit.block_hash, None)
        self.cached_this_step.discard(unit.block_hash)

        parent = unit.parent
        if parent is not None:
            parent.children.discard(unit)
            unit.parent = None
            if parent.is_evictable_leaf:
                self._push_leaf(parent)

        before = self.block_pool.free_block_queue.num_free_blocks
        if unit.exclusive_qsa_blocks:
            for blk in unit.exclusive_qsa_blocks:
                if self.qsa_blk_to_unit.get(blk.block_id) is unit:
                    del self.qsa_blk_to_unit[blk.block_id]
                    if blk.ref_cnt == 1:
                        self._reclaimable_qsa_count -= 1
            self.block_pool.free_blocks(reversed(unit.exclusive_qsa_blocks))
            unit.exclusive_qsa_blocks.clear()

        slab = unit.slab
        slab.release_slot(unit.sub_slot)
        if slab.used_count == 0:
            self._nonempty_slab_blocks -= len(slab.blocks)
            self.partial_slabs.pop(slab.slab_id, None)
            self.slabs.pop(slab.slab_id, None)
            self.block_pool.free_blocks(reversed(slab.blocks))
        else:
            self.partial_slabs[slab.slab_id] = slab
        return max(0, self.block_pool.free_block_queue.num_free_blocks - before)

    def evict_until_free(self, target_free_blocks: int) -> int:
        if self._in_eviction:
            return 0
        self._in_eviction = True
        freed_total = 0
        try:
            while self.block_pool.free_block_queue.num_free_blocks < target_free_blocks:
                victim = self._pop_evictable_leaf()
                if victim is None:
                    break
                freed_total += self._evict_unit(victim)
        finally:
            self._in_eviction = False
        return freed_total

    def _acquire_slab_slot(self) -> tuple[StateTierSlab, int] | None:
        if self.partial_slabs:
            best = max(self.partial_slabs.values(), key=lambda s: s.used_count)
            return best, best.alloc_sub_slot()

        needed = self.num_gdn_groups
        if self.block_pool.free_block_queue.num_free_blocks < needed:
            if self.block_pool.get_num_free_blocks() < needed:
                return None
            self.evict_until_free(needed)
            if self.block_pool.free_block_queue.num_free_blocks < needed:
                return None

        blocks = self.block_pool.free_block_queue.popleft_n(needed)
        for blk in blocks:
            self.block_pool._maybe_evict_cached_block(blk)
            blk.ref_cnt += 1
            blk.reset_hash()

        slab_id = self._next_slab_id
        self._next_slab_id += 1
        slab = StateTierSlab(slab_id=slab_id, blocks=blocks, capacity=self.slab_capacity)
        self.slabs[slab_id] = slab
        self.partial_slabs[slab_id] = slab
        return slab, 0

    def _find_parent_and_split_candidates(
        self,
        num_tokens: int,
        qsa_blocks: Sequence[KVCacheBlock],
        req_block_hashes: BlockHashList,
    ) -> tuple[StateTierCheckpointUnit | None, list[KVCacheBlock], list[StateTierCheckpointUnit]]:
        resolved = resolve_block_hashes(req_block_hashes, self.hash_block_size, self.block_size)
        num_full = num_tokens // self.block_size
        parent: StateTierCheckpointUnit | None = None
        for idx in range(min(num_full - 1, len(resolved)) - 1, -1, -1):
            cand = self.hash_to_unit.get(resolved[idx])
            if cand is not None and not cand.evicted:
                parent = cand
                break

        parent_blocks = (parent.num_tokens // self.block_size) if parent is not None else 0
        own_qsa: list[KVCacheBlock] = []
        split_children: set[StateTierCheckpointUnit] = set()
        for blk in qsa_blocks[parent_blocks:num_full]:
            if blk.is_null:
                continue
            owner = self.qsa_blk_to_unit.get(blk.block_id)
            if owner is None:
                own_qsa.append(blk)
            elif owner.num_tokens > num_tokens:
                split_children.add(owner)
                own_qsa.append(blk)
        return parent, own_qsa, list(split_children)

    def create_checkpoint(
        self,
        block_hash: BlockHash,
        num_tokens: int,
        qsa_blocks: Sequence[KVCacheBlock],
        req_block_hashes: BlockHashList,
    ) -> StateTierCheckpointUnit | None:
        """Allocate a slab sub-slot and register a new resting checkpoint unit."""
        if block_hash in self.hash_to_unit:
            return None
        acquired = self._acquire_slab_slot()
        if acquired is None:
            self.num_skipped_snapshots += 1
            return None
        slab, sub_slot = acquired

        parent, own_qsa, split_children = self._find_parent_and_split_candidates(
            num_tokens, qsa_blocks, req_block_hashes
        )
        unit_id = self._next_unit_id
        self._next_unit_id += 1
        unit = StateTierCheckpointUnit(
            unit_id=unit_id,
            block_hash=block_hash,
            num_tokens=num_tokens,
            slab=slab,
            sub_slot=sub_slot,
            parent=parent,
            exclusive_qsa_blocks=own_qsa,
            delta_tokens=num_tokens - (parent.num_tokens if parent is not None else 0),
            l_acc=self.clock_L,
        )

        if slab.used_count == 0:
            self._nonempty_slab_blocks += len(slab.blocks)
        slab.bind_slot(sub_slot, unit)
        if slab.used_count >= slab.capacity:
            self.partial_slabs.pop(slab.slab_id, None)

        own_ids = {b.block_id for b in own_qsa}
        newly_touched = [blk for blk in own_qsa if blk.block_id not in self.qsa_blk_to_unit]
        if newly_touched:
            # Touch before registering in qsa_blk_to_unit so the BlockPool observer
            # does not double-count freshly claimed checkpoint references.
            self.block_pool.touch(newly_touched)
        for blk in own_qsa:
            prev_owner = self.qsa_blk_to_unit.get(blk.block_id)
            self.qsa_blk_to_unit[blk.block_id] = unit
            if prev_owner is None and blk.ref_cnt == 1:
                self._reclaimable_qsa_count += 1

        if parent is not None:
            parent.children.add(unit)
        for child in split_children:
            child.exclusive_qsa_blocks = [b for b in child.exclusive_qsa_blocks if b.block_id not in own_ids]
            if child.parent is not None:
                child.parent.children.discard(child)
            child.parent = unit
            unit.children.add(child)
            child.delta_tokens = max(1, child.num_tokens - unit.num_tokens)
            if child.is_evictable_leaf:
                self._push_leaf(child)

        self.hash_to_unit[block_hash] = unit
        self.cached_this_step.add(block_hash)
        self.num_snapshots += 1
        if unit.is_evictable_leaf:
            self._push_leaf(unit)
        return unit

    def clear_all(self) -> None:
        """Evict all unpinned units (called on ``BlockPool.reset_prefix_cache``)."""
        while leaves := [u for u in self.hash_to_unit.values() if u.is_evictable_leaf]:
            for leaf in leaves:
                if leaf.is_evictable_leaf:
                    self._evict_unit(leaf)
        self.cached_this_step.clear()
        self._evict_heap.clear()
        if not self.hash_to_unit:
            self._reclaimable_qsa_count = 0
            self._nonempty_slab_blocks = 0
            self.clock_L = 0.0


class _StateTierBaseManager(SingleTypeKVCacheManager):
    """Shared dual-version base for StateTier GDN and PLE single-type managers."""

    _owns_running_block: bool

    def __init__(self, kv_cache_spec_or_group: Any, block_pool: BlockPool, **kwargs: Any) -> None:
        super().__init__(kv_cache_spec_or_group, block_pool, **kwargs)
        self.mamba_cache_mode = "none"

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        *args: Any,
        alignment_tokens: int = 1,
        **kwargs: Any,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        pool = getattr(block_pool, "statetier_pool", None)
        hit_len = pool.lookup_hit_length(block_hashes, max_length, alignment_tokens) if pool is not None else 0
        return tuple([] for _ in kv_cache_group_ids), hit_len

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        return

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int] = (),
    ) -> None:
        return

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        return

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0

    @abstractmethod
    def _claim_running_block(self, request_id: str, record_for_zeroing: bool = True) -> list[KVCacheBlock]:
        """Claim the single running slot or alias the owning GDN0 group."""

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> int:
        return int(self._owns_running_block and not self.req_to_blocks.get(request_id))

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        self._claim_running_block(request_id, record_for_zeroing)

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> list[KVCacheBlock]:
        return self._claim_running_block(request_id)


class StateTierGDNManager(_StateTierBaseManager):
    """Manages 1 exact FP32 running block per active request for one GDN group."""

    _owns_running_block = True

    def _claim_running_block(self, request_id: str, record_for_zeroing: bool = True) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        if req_blocks:
            return []
        new_blocks = self.block_pool.get_new_blocks(1)
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids and record_for_zeroing:
            self.new_block_ids.extend(b.block_id for b in new_blocks)
        return new_blocks


class StateTierPLEManager(_StateTierBaseManager):
    """Zero-block PLE manager that aliases GDN group 0's running ``block_id``."""

    _owns_running_block = False

    def __init__(
        self,
        kv_cache_spec_or_group: Any,
        block_pool: BlockPool,
        gdn0_manager: StateTierGDNManager,
        **kwargs: Any,
    ) -> None:
        super().__init__(kv_cache_spec_or_group, block_pool, **kwargs)
        self.gdn0_manager = gdn0_manager

    def _claim_running_block(self, request_id: str, record_for_zeroing: bool = True) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        if req_blocks:
            return []
        gdn0_blocks = self.gdn0_manager.req_to_blocks[request_id]
        assert len(gdn0_blocks) == 1, f"Expected 1 GDN0 running block, got {len(gdn0_blocks)}"
        mirrored = [gdn0_blocks[0]]
        req_blocks.extend(mirrored)
        return mirrored

    def free(self, request_id: str) -> None:
        self.req_to_blocks.pop(request_id, None)
        self.num_cached_block.pop(request_id, None)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self.free(request_id)
        return []
