# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""StateTier elastic recurrent-state pool, value-aware coupled eviction, and coordinator mixin.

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
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList, KVCacheBlock, resolve_block_hashes
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, ManagerConfig, PrefixLookupGroup

from vllm_ascend.ascend_config import (
    is_statetier_active,
    is_statetier_enabled,
    is_statetier_supported_scheduler_cls,
    resolve_statetier_slab_capacity,
    set_statetier_active,
)
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts

__all__ = [
    "StateTierCheckpointUnit",
    "StateTierGDNManager",
    "StateTierPLEManager",
    "StateTierPool",
    "StateTierSlab",
    "_StateTierCoordinatorMixin",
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
        return self.l_acc + ((1.0 + math.log2(max(self.restore_count, 1))) * self.delta_tokens) / footprint


class StateTierPool:
    """Elastic pool managing N:1 packed INT8 resting checkpoints and coupled eviction."""

    def __init__(
        self, block_pool: BlockPool, num_gdn_groups: int, slab_capacity: int, block_size: int, hash_block_size: int
    ) -> None:
        self.block_pool, self.num_gdn_groups, self.slab_capacity = block_pool, num_gdn_groups, slab_capacity
        self.block_size, self.hash_block_size = block_size, hash_block_size
        self.state_block_cost = float(num_gdn_groups) / float(slab_capacity)
        self._next_slab_id = self._next_unit_id = 1
        self.slabs: dict[int, StateTierSlab] = {}
        self.partial_slabs: dict[int, StateTierSlab] = {}
        self.hash_to_unit: dict[BlockHash, StateTierCheckpointUnit] = {}
        self.qsa_blk_to_unit: dict[int, StateTierCheckpointUnit] = {}
        self._shared_qsa_dependents: dict[int, set[StateTierCheckpointUnit]] = {}
        self.pinned_units: set[StateTierCheckpointUnit] = set()
        self.cached_this_step: set[BlockHash] = set()
        self.clock_L, self._in_eviction = 0.0, False
        self._evict_heap: list[tuple[float, int, int, StateTierCheckpointUnit]] = []
        self._reclaimable_qsa_count = self._nonempty_slab_blocks = 0
        self.num_snapshots = self.num_restores = self.num_evictions = self.num_skipped_snapshots = 0
        # Weak ref avoids a reference cycle with BlockPool ref-count observers.
        block_pool._statetier_ref_pool = weakref.ref(self)  # type: ignore[attr-defined]
        msg = "StateTierPool initialized: num_gdn_groups=%d, slab_capacity=%d (%.2f blks/ckpt), block_size=%d"
        logger.info(msg, num_gdn_groups, slab_capacity, self.state_block_cost, block_size)

    def new_step_starts(self) -> None:
        self.cached_this_step.clear()

    def has_hash(self, block_hash: BlockHash) -> bool:
        return block_hash in self.hash_to_unit

    def lookup(self, block_hash: BlockHash) -> StateTierCheckpointUnit | None:
        return None if block_hash in self.cached_this_step else self.hash_to_unit.get(block_hash)

    def lookup_hit_length(self, block_hashes: BlockHashList, max_length: int, alignment_tokens: int = 1) -> int:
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

    def _collect_protected_units(self, extra: StateTierCheckpointUnit | None = None) -> set[StateTierCheckpointUnit]:
        protected: set[StateTierCheckpointUnit] = set()
        for u in (*self.pinned_units, *(() if extra is None else (extra,))):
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
        protected_qsa_ids = {blk.block_id for u in protected for blk in u.exclusive_qsa_blocks if blk.ref_cnt == 1}
        for blk_id, deps in self._shared_qsa_dependents.items():
            if blk_id not in protected_qsa_ids and not deps.isdisjoint(protected):
                if (owner := self.qsa_blk_to_unit.get(blk_id)) is not None and any(
                    b.block_id == blk_id and b.ref_cnt == 1 for b in owner.exclusive_qsa_blocks
                ):
                    protected_qsa_ids.add(blk_id)
        protected_slab_blocks = sum(len(slab.blocks) for slab in {u.slab.slab_id: u.slab for u in protected}.values())
        return max(
            0,
            (self._reclaimable_qsa_count - len(protected_qsa_ids))
            + (self._nonempty_slab_blocks - protected_slab_blocks),
        )

    def _pop_evictable_leaf(self) -> StateTierCheckpointUnit | None:
        while self._evict_heap:
            prio, _, ver, unit = heapq.heappop(self._evict_heap)
            if not unit.is_evictable_leaf or unit.heap_version != ver:
                continue
            self.clock_L = max(self.clock_L, prio)
            return unit
        return None

    def _release_slab_slot(self, slab: StateTierSlab, sub_slot: int) -> None:
        slab.release_slot(sub_slot)
        if slab.used_count == 0:
            self._nonempty_slab_blocks -= len(slab.blocks)
            self.partial_slabs.pop(slab.slab_id, None)
            self.slabs.pop(slab.slab_id, None)
            self.block_pool.free_blocks(reversed(slab.blocks))
        else:
            self.partial_slabs[slab.slab_id] = slab

    def _release_or_handoff_qsa_blocks(self, unit: StateTierCheckpointUnit) -> None:
        """Release ``unit``'s exclusive QSA blocks, handing off any shared-prefix blocks to live siblings."""
        for blk_id in list(self._shared_qsa_dependents):
            deps = self._shared_qsa_dependents[blk_id]
            if unit in deps and self.qsa_blk_to_unit.get(blk_id) is not unit:
                deps.discard(unit)
                if len(deps) <= 1:
                    self._shared_qsa_dependents.pop(blk_id, None)

        if not unit.exclusive_qsa_blocks:
            return
        to_free: list[KVCacheBlock] = []
        for blk in unit.exclusive_qsa_blocks:
            if self.qsa_blk_to_unit.get(blk.block_id) is not unit:
                continue
            if (shared_deps := self._shared_qsa_dependents.get(blk.block_id)) is not None:
                shared_deps.discard(unit)
                if live_deps := {d for d in shared_deps if not d.evicted}:
                    next_owner = min(live_deps, key=lambda u: u.unit_id)
                    self.qsa_blk_to_unit[blk.block_id] = next_owner
                    if all(b.block_id != blk.block_id for b in next_owner.exclusive_qsa_blocks):
                        next_owner.exclusive_qsa_blocks.insert(0, blk)
                    if next_owner.is_evictable_leaf:
                        self._push_leaf(next_owner)
                    if len(live_deps) == 1:
                        self._shared_qsa_dependents.pop(blk.block_id, None)
                    else:
                        self._shared_qsa_dependents[blk.block_id] = live_deps
                    continue
                self._shared_qsa_dependents.pop(blk.block_id, None)
            del self.qsa_blk_to_unit[blk.block_id]
            if blk.ref_cnt == 1:
                self._reclaimable_qsa_count -= 1
            to_free.append(blk)
        if to_free:
            self.block_pool.free_blocks(reversed(to_free))
        unit.exclusive_qsa_blocks.clear()

    def _evict_unit(self, unit: StateTierCheckpointUnit) -> int:
        assert unit.is_evictable_leaf
        unit.evicted = True
        self.num_evictions += 1
        self.hash_to_unit.pop(unit.block_hash, None)
        self.cached_this_step.discard(unit.block_hash)

        if (parent := unit.parent) is not None:
            parent.children.discard(unit)
            unit.parent = None
            if parent.is_evictable_leaf:
                self._push_leaf(parent)

        before = self.block_pool.free_block_queue.num_free_blocks
        self._release_or_handoff_qsa_blocks(unit)
        self._release_slab_slot(unit.slab, unit.sub_slot)
        return max(0, self.block_pool.free_block_queue.num_free_blocks - before)

    def abort_checkpoint(self, unit: StateTierCheckpointUnit) -> None:
        """Unpin and tear down an unexecuted in-step snapshot checkpoint."""
        if unit.evicted:
            return
        if unit.pin_count > 0:
            unit.pin_count -= 1
            if unit.pin_count == 0:
                self.pinned_units.discard(unit)
        unit.evicted = True
        self.num_snapshots = max(0, self.num_snapshots - 1)
        self.hash_to_unit.pop(unit.block_hash, None)
        self.cached_this_step.discard(unit.block_hash)

        parent = unit.parent
        if parent is not None:
            parent.children.discard(unit)
            unit.parent = None

        if unit.children:
            children = sorted(unit.children, key=lambda c: c.unit_id)
            unit.children.clear()
            for child in children:
                child.parent = parent
                if parent is not None:
                    parent.children.add(child)
                child.delta_tokens = max(1, child.num_tokens - (parent.num_tokens if parent is not None else 0))
            for deps in self._shared_qsa_dependents.values():
                if unit in deps:
                    deps.discard(unit)
                    deps.update(children)
            if unit.exclusive_qsa_blocks:
                inheritor = children[0]
                for blk in unit.exclusive_qsa_blocks:
                    if self.qsa_blk_to_unit.get(blk.block_id) is unit:
                        self.qsa_blk_to_unit[blk.block_id] = inheritor
                    if len(children) >= 2 or blk.block_id in self._shared_qsa_dependents:
                        deps = self._shared_qsa_dependents.setdefault(blk.block_id, set())
                        deps.discard(unit)
                        deps.update(children)
                inheritor.exclusive_qsa_blocks = list(unit.exclusive_qsa_blocks) + inheritor.exclusive_qsa_blocks
                unit.exclusive_qsa_blocks.clear()
            for child in children:
                if child.is_evictable_leaf:
                    self._push_leaf(child)
        else:
            self._release_or_handoff_qsa_blocks(unit)
            if parent is not None and parent.is_evictable_leaf:
                self._push_leaf(parent)

        self._release_slab_slot(unit.slab, unit.sub_slot)

    def evict_until_free(self, target_free_blocks: int) -> int:
        if self._in_eviction:
            return 0
        self._in_eviction = True
        freed_total = 0
        try:
            while self.block_pool.free_block_queue.num_free_blocks < target_free_blocks:
                if (victim := self._pop_evictable_leaf()) is None:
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

    def _owns_or_shares(self, unit: StateTierCheckpointUnit, blk: KVCacheBlock) -> bool:
        return self.qsa_blk_to_unit.get(blk.block_id) is unit or unit in self._shared_qsa_dependents.get(
            blk.block_id, ()
        )

    def _find_parent_and_split_candidates(
        self, num_tokens: int, qsa_blocks: Sequence[KVCacheBlock], req_block_hashes: BlockHashList
    ) -> tuple[Any, list[KVCacheBlock], list[StateTierCheckpointUnit], list[tuple[KVCacheBlock, Any]]]:
        resolved = resolve_block_hashes(req_block_hashes, self.hash_block_size, self.block_size)
        num_full = num_tokens // self.block_size
        parent: StateTierCheckpointUnit | None = None
        for idx in range(min(num_full - 1, len(resolved)) - 1, -1, -1):
            cand_hash = resolved[idx]
            # Never parent on an unexecuted in-step checkpoint whose physical QSA blocks may roll back.
            if (
                cand_hash not in self.cached_this_step
                and (cand := self.hash_to_unit.get(cand_hash))
                and not cand.evicted
            ):
                cand_blk = qsa_blocks[idx] if idx < len(qsa_blocks) else None
                if cand_blk is None or cand_blk.is_null or self._owns_or_shares(cand, cand_blk):
                    parent = cand
                    break

        parent_blocks = (parent.num_tokens // self.block_size) if parent is not None else 0
        # Split an existing longer unit only when it shares the same parent and owns/shares every prefix block.
        prefix_slice = qsa_blocks[parent_blocks:num_full]
        tail_blk = qsa_blocks[num_full - 1] if parent_blocks < num_full <= len(qsa_blocks) else None
        split_target: StateTierCheckpointUnit | None = None
        if tail_blk is not None and not tail_blk.is_null and (cand_c := self.qsa_blk_to_unit.get(tail_blk.block_id)):
            if cand_c.parent is parent and cand_c.num_tokens > num_tokens:
                if all(b.is_null or self._owns_or_shares(cand_c, b) for b in prefix_slice):
                    split_target = cand_c

        own_qsa: list[KVCacheBlock] = []
        shared_qsa: list[tuple[KVCacheBlock, Any]] = []
        for blk in prefix_slice:
            if not blk.is_null:
                owner = self.qsa_blk_to_unit.get(blk.block_id)
                if owner is None or owner is split_target:
                    own_qsa.append(blk)
                else:
                    shared_qsa.append((blk, owner))
        return parent, own_qsa, ([split_target] if split_target is not None else []), shared_qsa

    def create_checkpoint(
        self, block_hash: BlockHash, num_tokens: int, qsa_blocks: Sequence[KVCacheBlock], req_hashes: BlockHashList
    ) -> StateTierCheckpointUnit | None:
        """Allocate a slab sub-slot and register a new resting checkpoint unit."""
        if block_hash in self.hash_to_unit:
            return None
        if (acquired := self._acquire_slab_slot()) is None:
            self.num_skipped_snapshots += 1
            return None
        slab, sub_slot = acquired
        parent, own_qsa, split_children, shared_qsa = self._find_parent_and_split_candidates(
            num_tokens, qsa_blocks, req_hashes
        )
        unit_id = self._next_unit_id
        self._next_unit_id += 1
        delta = num_tokens - (parent.num_tokens if parent is not None else 0)
        unit = StateTierCheckpointUnit(
            unit_id, block_hash, num_tokens, slab, sub_slot, parent, own_qsa, delta, self.clock_L
        )
        if slab.used_count == 0:
            self._nonempty_slab_blocks += len(slab.blocks)
        slab.bind_slot(sub_slot, unit)
        if slab.used_count >= slab.capacity:
            self.partial_slabs.pop(slab.slab_id, None)

        own_ids = {b.block_id for b in own_qsa}
        if newly_touched := [blk for blk in own_qsa if blk.block_id not in self.qsa_blk_to_unit]:
            # Touch before registering in qsa_blk_to_unit so BlockPool observers do not double-count.
            self.block_pool.touch(newly_touched)
        for blk in own_qsa:
            prev_owner = self.qsa_blk_to_unit.get(blk.block_id)
            self.qsa_blk_to_unit[blk.block_id] = unit
            if blk.block_id in self._shared_qsa_dependents:
                self._shared_qsa_dependents[blk.block_id].add(unit)
            if prev_owner is None and blk.ref_cnt == 1:
                self._reclaimable_qsa_count += 1
        for blk, owner in shared_qsa:
            deps = self._shared_qsa_dependents.setdefault(blk.block_id, set())
            if not owner.evicted:
                deps.add(owner)
            deps.add(unit)

        if parent is not None:
            parent.children.add(unit)
        for child in split_children:
            child.exclusive_qsa_blocks = [b for b in child.exclusive_qsa_blocks if b.block_id not in own_ids]
            if (old_parent := child.parent) is not None:
                old_parent.children.discard(child)
                if old_parent.is_evictable_leaf:
                    self._push_leaf(old_parent)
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
            self._shared_qsa_dependents.clear()
            self._reclaimable_qsa_count = self._nonempty_slab_blocks = 0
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

    def _noop(self, *args: Any, **kwargs: Any) -> None:
        return

    add_local_computed_blocks = cache_blocks = remove_skipped_blocks = _noop

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0

    @abstractmethod
    def _claim_running_block(self, request_id: str, record_for_zeroing: bool = True) -> list[KVCacheBlock]:
        """Claim the single running slot or alias the owning GDN0 group."""

    def get_num_blocks_to_allocate(self, request_id: str, *args: Any, **kwargs: Any) -> int:
        return int(self._owns_running_block and not self.req_to_blocks.get(request_id))

    def allocate_external_computed_blocks(
        self, request_id: str, _n_loc: int, _n_ext: int, record_for_zeroing: bool = True, *args: Any, **kwargs: Any
    ) -> None:
        self._claim_running_block(request_id, record_for_zeroing)

    def allocate_new_blocks(self, request_id: str, *args: Any, **kwargs: Any) -> list[KVCacheBlock]:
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
        self, kv_cache_spec_or_group: Any, block_pool: BlockPool, gdn0_manager: StateTierGDNManager, **kwargs: Any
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


def _identify_statetier_groups(kv_cache_config: KVCacheConfig) -> tuple[list[int], list[int], int | None]:
    """Identify GDN (2-tensor Mamba), PLE (1-tensor Mamba), and full-attention group IDs."""
    gdn_gids, ple_gids, qsa_gid = [], [], None
    for i, group in enumerate(kv_cache_config.kv_cache_groups):
        first_spec = next(iter(get_group_layer_layouts(group).values()), None)
        if isinstance(first_spec, MambaSpec):
            if len(first_spec.shapes) == 2:
                gdn_gids.append(i)
            elif len(first_spec.shapes) == 1:
                ple_gids.append(i)
        elif qsa_gid is None and issubclass(group.manager_cls, FullAttentionManager):
            qsa_gid = i
    return gdn_gids, ple_gids, qsa_gid


def _resolve_aligned_hash(pool: StateTierPool, block_hashes: BlockHashList, num_tokens: int) -> BlockHash | None:
    if num_tokens <= 0 or num_tokens % pool.block_size != 0:
        return None
    resolved = resolve_block_hashes(block_hashes, pool.hash_block_size, pool.block_size)
    blk_idx = num_tokens // pool.block_size - 1
    return resolved[blk_idx] if 0 <= blk_idx < len(resolved) else None


def _is_descendant(node: Any, ancestor: Any) -> bool:
    p = node.parent
    while p is not None and p is not ancestor:
        p = p.parent
    return p is ancestor


def _evict_unprotected_subtree(pool: StateTierPool, root: Any, protected: set[Any]) -> bool:
    evicted_any = False
    while root.children:
        leaf = next(
            (
                u
                for u in pool.hash_to_unit.values()
                if u.is_evictable_leaf and u not in protected and _is_descendant(u, root)
            ),
            None,
        )
        if leaf is None:
            break
        pool._evict_unit(leaf)
        evicted_any = True
    if root.is_evictable_leaf:
        pool._evict_unit(root)
        evicted_any = True
    return evicted_any


class _StateTierCoordinatorMixin:
    """Shared StateTier lifecycle mixin for Ascend's HybridKVCacheCoordinator."""

    block_pool: Any
    kv_cache_config: Any
    single_type_managers: tuple[Any, ...]
    group_block_sizes: tuple[int, ...]
    attention_groups: list[PrefixLookupGroup]
    scheduler_block_size: Any
    retention_interval: Any
    enable_partial_hash_hits: bool
    statetier_pool: StateTierPool | None = None

    def _init_statetier_native(
        self, kv_cache_config: KVCacheConfig, enable_caching: bool, hash_block_size: int
    ) -> None:
        """Initialize StateTierPool and replace Mamba/PLE managers when authoritative gates pass."""
        self.statetier_pool = None
        self._statetier_gdn_gids: list[int] = []
        self._statetier_ple_gids: list[int] = []
        self._statetier_qsa_gid: int | None = None
        self._pending_st_restores: list[tuple[str, Any, tuple[int, ...]]] = []
        self._pending_st_snapshots: list[tuple[str, Any, tuple[int, ...]]] = []
        self._pending_st_pinned_units: list[Any] = []
        self._pending_st_newly_cached_qsa: dict[str, tuple[int, list[KVCacheBlock]]] = {}
        self._st_in_allocate_slots = False
        gdn_gids, ple_gids, qsa_gid = _identify_statetier_groups(kv_cache_config)
        eligible = (
            enable_caching and bool(gdn_gids) and qsa_gid is not None and all(pg > gdn_gids[0] for pg in ple_gids)
        )
        dcp_ws = getattr(self, "dcp_world_size", 1)
        slab_capacity = resolve_statetier_slab_capacity(
            None, kv_cache_config, enable_caching=eligible, dcp_world_size=dcp_ws
        )
        if slab_capacity is None or qsa_gid is None:
            return

        gdn0_bs = kv_cache_config.kv_cache_groups[gdn_gids[0]].block_size
        self.statetier_pool = StateTierPool(self.block_pool, len(gdn_gids), slab_capacity, gdn0_bs, hash_block_size)
        self.block_pool.statetier_pool = self.statetier_pool
        self._statetier_gdn_gids, self._statetier_ple_gids, self._statetier_qsa_gid = gdn_gids, ple_gids, qsa_gid

        kw: dict[str, Any] = {"block_pool": self.block_pool, "enable_caching": enable_caching, "dcp_world_size": 1}
        kw |= {"scheduler_block_size": self.scheduler_block_size, "retention_interval": self.retention_interval}
        managers, zero = list(self.single_type_managers), kv_cache_config.needs_kv_cache_zeroing
        for gid in gdn_gids:
            grp = kv_cache_config.kv_cache_groups[gid]
            managers[gid] = StateTierGDNManager(grp, kv_cache_group_id=gid, needs_kv_cache_zeroing=zero, **kw)
        for gid in ple_gids:
            grp, g0 = kv_cache_config.kv_cache_groups[gid], managers[gdn_gids[0]]
            managers[gid] = StateTierPLEManager(
                grp, gdn0_manager=g0, kv_cache_group_id=gid, needs_kv_cache_zeroing=False, **kw
            )
        self.single_type_managers = tuple(managers)
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)
        self.enable_partial_hash_hits = False
        alignment = self._cache_hit_alignment_tokens  # type: ignore[attr-defined]
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = alignment

        # Route StateTier GDN/PLE groups through StateTierGDNManager.find_longest_cache_hit.
        st_gids = set(gdn_gids) | set(ple_gids)
        rebuilt, st_lookup_ids, st_params = [], [], None
        for group in self.attention_groups:
            if kept := [gid for gid in group.group_ids if gid not in st_gids]:
                rebuilt.append(PrefixLookupGroup(group.manager_config, group.block_size, kept))
            if taken := [gid for gid in group.group_ids if gid in st_gids]:
                st_lookup_ids.extend(taken)
                st_params = st_params or group.manager_config.params
        if st_lookup_ids and st_params is not None:
            rebuilt.append(PrefixLookupGroup(ManagerConfig(StateTierGDNManager, st_params), gdn0_bs, st_lookup_ids))
        self.attention_groups = rebuilt
        msg = "StateTier active: gdn_gids=%s, ple_gids=%s, qsa_gid=%d, slab_capacity=%d"
        logger.info(msg, gdn_gids, ple_gids, qsa_gid, slab_capacity)

    def new_step_starts(self) -> None:
        super().new_step_starts()  # type: ignore[misc]
        if self.statetier_pool is not None:
            self.statetier_pool.new_step_starts()

    def statetier_try_pin_hit(self, request: Any, num_new_computed_tokens: int) -> Any:
        pool = self.statetier_pool
        if pool is None:
            return None
        target_hash = _resolve_aligned_hash(pool, request.block_hashes, num_new_computed_tokens)
        if (unit := pool.lookup(target_hash) if target_hash is not None else None) is None:
            return None
        pool.pin_unit(unit)
        self._pending_st_pinned_units.append(unit)
        return unit

    def _drop_pending_pinned_unit(self, unit: Any) -> None:
        for idx in range(len(self._pending_st_pinned_units) - 1, -1, -1):
            if self._pending_st_pinned_units[idx] is unit:
                self._pending_st_pinned_units.pop(idx)
                break

    def statetier_abort_hit(self, unit: Any) -> None:
        if self.statetier_pool is not None and unit is not None:
            self.statetier_pool.unpin_unit(unit)
            self._drop_pending_pinned_unit(unit)

    def _make_op(self, run_blks: Iterable[int], unit: StateTierCheckpointUnit) -> tuple[int, ...]:
        return (*run_blks, *(b.block_id for b in unit.slab.blocks), unit.sub_slot)

    def statetier_emit_restore(self, request_id: str, unit: Any) -> None:
        if self.statetier_pool is not None and unit is not None:
            run_blks = (
                self.single_type_managers[g].req_to_blocks[request_id][0].block_id for g in self._statetier_gdn_gids
            )
            self._pending_st_restores.append((request_id, unit, self._make_op(run_blks, unit)))

    def statetier_pin_hit_qsa_owners(self, new_computed_blocks: Any) -> list[Any]:
        """Temporarily pin checkpoint owners of physical QSA hit blocks during admission."""
        pool, qsa_gid = self.statetier_pool, self._statetier_qsa_gid
        blocks_by_group = getattr(new_computed_blocks, "blocks", None)
        if pool is None or qsa_gid is None or not blocks_by_group or qsa_gid >= len(blocks_by_group):
            return []
        owners, seen = [], set()
        for blk in blocks_by_group[qsa_gid]:
            if not blk.is_null and (owner := pool.qsa_blk_to_unit.get(blk.block_id)) is not None:
                if owner.unit_id not in seen:
                    seen.add(owner.unit_id)
                    pool.pin_unit(owner)
                    owners.append(owner)
        return owners

    def statetier_evict_blocking_hit_owners(
        self, owners: Sequence[Any], new_computed_blocks: Any, protected_unit: Any = None
    ) -> bool:
        """Evict unpinned hit-block owners holding unrelated suffix/slab capacity to prevent livelock."""
        pool, qsa_gid = self.statetier_pool, self._statetier_qsa_gid
        blocks_by_group = getattr(new_computed_blocks, "blocks", None)
        if pool is None or qsa_gid is None or not blocks_by_group or qsa_gid >= len(blocks_by_group):
            return False
        hit_ids = {b.block_id for b in blocks_by_group[qsa_gid] if not b.is_null}
        protected = pool._collect_protected_units(protected_unit)
        evicted_any = False
        for owner in owners:
            if owner.evicted or owner in protected:
                continue
            has_extra_qsa = any(b.block_id not in hit_ids and b.ref_cnt == 1 for b in owner.exclusive_qsa_blocks)
            if has_extra_qsa or all(u is None or u not in protected for u in owner.slab.slots):
                evicted_any = _evict_unprotected_subtree(pool, owner, protected) or evicted_any
        return evicted_any

    def statetier_evict_self_blocking_hit(
        self, unit: Any, request: Any, cold_tokens_main: int, cold_tokens_slot: int, **kw: Any
    ) -> bool:
        """Evict an otherwise-unpinned restore checkpoint whose slab blocks cold admission when idle."""
        pool = self.statetier_pool
        if pool is None or self._statetier_qsa_gid is None or unit is None or unit.evicted or unit.pin_count > 0:
            return False
        protected = pool._collect_protected_units()
        if unit in protected or any(u is not None and u in protected for u in unit.slab.slots):
            return False
        empty_computed: tuple[list[KVCacheBlock], ...] = tuple([] for _ in self.single_type_managers)
        prefill_end, enc_toks = max(request.num_prompt_tokens, request.num_tokens - 1), kw.get("num_encoder_tokens", 0)

        def _needed(toks: int, main_toks: int, cap: bool = False) -> int:
            nkw = {"request_id": request.request_id, "num_tokens": toks, "new_computed_blocks": empty_computed}
            nkw |= {"num_encoder_tokens": enc_toks, "total_computed_tokens": 0, "num_local_computed_tokens": 0}
            nkw |= {"num_tokens_main_model": main_toks, "apply_admission_cap": cap, "prefill_end": prefill_end}
            return self.get_num_blocks_to_allocate(**nkw)  # type: ignore[attr-defined]

        cold_needed = _needed(cold_tokens_slot, cold_tokens_main)
        if kw.get("full_sequence_must_fit", False):
            max_len = kw.get("max_model_len")
            full_toks = min(request.num_tokens, max_len) if max_len is not None else request.num_tokens
            cold_needed = max(cold_needed, _needed(full_toks, full_toks, cap=True))
        if cold_needed > self.block_pool.get_num_free_blocks() - kw.get("reserved_blocks", 0):
            return False
        return _evict_unprotected_subtree(pool, unit, protected)

    def cache_blocks(self, request: Any, num_computed_tokens: int) -> None:
        pool, qsa_gid = self.statetier_pool, self._statetier_qsa_gid
        if pool is None or qsa_gid is None or not getattr(self, "_st_in_allocate_slots", False):
            super().cache_blocks(request, num_computed_tokens)  # type: ignore[misc]
            return
        qsa_mgr = self.single_type_managers[qsa_gid]
        req_id = request.request_id
        num_full_blocks = num_computed_tokens // qsa_mgr.block_size
        start = qsa_mgr.num_cached_block.get(req_id, 0)
        if num_full_blocks <= start:
            super().cache_blocks(request, num_computed_tokens)  # type: ignore[misc]
            return
        req_blocks = qsa_mgr.req_to_blocks.get(req_id, ())
        candidates = [blk for blk in req_blocks[start:num_full_blocks] if not blk.is_null and blk.block_hash is None]
        super().cache_blocks(request, num_computed_tokens)  # type: ignore[misc]
        if newly_cached := [blk for blk in candidates if blk.block_hash is not None]:
            if (entry := self._pending_st_newly_cached_qsa.get(req_id)) is None:
                self._pending_st_newly_cached_qsa[req_id] = (start, newly_cached)
            else:
                entry[1].extend(newly_cached)

    def statetier_maybe_snapshot(self, request: Any, step_end_tokens: int, num_tokens_to_cache: int) -> None:
        pool, qsa_gid = self.statetier_pool, self._statetier_qsa_gid
        if pool is None or qsa_gid is None or step_end_tokens > num_tokens_to_cache:
            return
        if (target_hash := _resolve_aligned_hash(pool, request.block_hashes, step_end_tokens)) is None or pool.has_hash(
            target_hash
        ):
            return
        qsa_blocks = self.single_type_managers[qsa_gid].req_to_blocks.get(request.request_id)
        if not qsa_blocks or len(qsa_blocks) < step_end_tokens // pool.block_size:
            return
        gdn_blocks = [
            self.single_type_managers[g].req_to_blocks.get(request.request_id) for g in self._statetier_gdn_gids
        ]
        if (
            not all(gdn_blocks)
            or (unit := pool.create_checkpoint(target_hash, step_end_tokens, qsa_blocks, request.block_hashes)) is None
        ):
            return
        pool.pin_unit(unit)
        self._pending_st_pinned_units.append(unit)
        self._pending_st_snapshots.append(
            (request.request_id, unit, self._make_op((blks[0].block_id for blks in gdn_blocks if blks), unit))
        )

    def _has_pending_st_ops(self) -> bool:
        return bool(self._pending_st_restores or self._pending_st_snapshots or self._pending_st_newly_cached_qsa)

    def statetier_abort_requests(self, request_ids: Iterable[str], *, restore_cached_cursor: bool = True) -> None:
        """Abort and unpin pending restore/snapshot ops and rollback uncomputed QSA cache entries."""
        pool = self.statetier_pool
        aborted = set(request_ids) if (pool is not None and self._has_pending_st_ops()) else set()
        if not aborted or pool is None:
            return
        for queue, abort_fn in (
            ("_pending_st_restores", pool.unpin_unit),
            ("_pending_st_snapshots", pool.abort_checkpoint),
        ):
            if entries := getattr(self, queue):
                kept = []
                for entry in entries:
                    if entry[0] in aborted:
                        abort_fn(entry[1])
                        self._drop_pending_pinned_unit(entry[1])
                    else:
                        kept.append(entry)
                setattr(self, queue, kept)
        if self._pending_st_newly_cached_qsa:
            qsa_mgr = (
                self.single_type_managers[self._statetier_qsa_gid] if self._statetier_qsa_gid is not None else None
            )
            unmat = getattr(pool.block_pool, "_unmaterialized_block_ids", None)
            for req_id in aborted:
                if cached_entry := self._pending_st_newly_cached_qsa.pop(req_id, None):
                    pre_cursor, newly_cached = cached_entry
                    for blk in newly_cached:
                        if blk.block_hash is not None:
                            pool.block_pool._maybe_evict_cached_block(blk)
                        if unmat is not None and blk.block_hash is None:
                            unmat.discard(blk.block_id)
                    if restore_cached_cursor and qsa_mgr is not None and req_id in qsa_mgr.num_cached_block:
                        qsa_mgr.num_cached_block[req_id] = min(qsa_mgr.num_cached_block[req_id], pre_cursor)

    def statetier_filter_pending_ops(
        self, *, preempted_req_ids: Iterable[str] | None = None, scheduled_req_ids: Any = None
    ) -> None:
        """Drop pending ops for unscheduled requests before emitting to workers."""
        if self.statetier_pool is None or not self._has_pending_st_ops():
            return
        if scheduled_req_ids is not None:
            pending = {r for r, _, _ in (*self._pending_st_restores, *self._pending_st_snapshots)} | set(
                self._pending_st_newly_cached_qsa
            )
            aborted = {req_id for req_id in pending if req_id not in scheduled_req_ids}
        else:
            aborted = set(preempted_req_ids or ())
        if aborted:
            self.statetier_abort_requests(aborted)

    def free(self, request: Any) -> None:
        if self.statetier_pool is not None and self._has_pending_st_ops():
            self.statetier_abort_requests((request.request_id,), restore_cached_cursor=False)
        super().free(request)  # type: ignore[misc]

    def pop_blocks_for_free(self, request: Any) -> list[KVCacheBlock]:
        if self.statetier_pool is not None and self._has_pending_st_ops():
            self.statetier_abort_requests((request.request_id,), restore_cached_cursor=False)
        return super().pop_blocks_for_free(request)  # type: ignore[misc]

    def take_statetier_ops(self) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[Any]]:
        if self.statetier_pool is not None:
            for _, unit, _ in self._pending_st_restores:
                self.statetier_pool.on_hit(unit)
        restores = [op for _, _, op in self._pending_st_restores]
        snapshots = [op for _, _, op in self._pending_st_snapshots]
        pinned = self._pending_st_pinned_units
        self._pending_st_restores, self._pending_st_snapshots, self._pending_st_pinned_units = [], [], []
        self._pending_st_newly_cached_qsa.clear()
        return restores, snapshots, pinned


def statetier_mamba_running_slots(config: Any, dcp_sharded: bool, vllm_config: Any) -> int | None:
    nspec = int(getattr(config.params, "num_speculative_blocks", 0) or 0)
    return 1 if (not dcp_sharded and nspec == 0 and is_statetier_active(vllm_config)) else None


def statetier_init_block_pool(bp: Any, orig_init: Any, *args: Any, **kwargs: Any) -> None:
    orig_init(bp, *args, **kwargs)
    bp.statetier_pool = bp._statetier_ref_pool = None


def statetier_get_num_free_blocks(bp: BlockPool, orig_free: Any) -> int:
    pool = getattr(bp, "statetier_pool", None)
    return orig_free(bp) + (pool.num_evictable_blocks() if pool is not None else 0)


def statetier_get_new_blocks(bp: BlockPool, orig_new: Any, num_blocks: int) -> list[KVCacheBlock]:
    if (pool := getattr(bp, "statetier_pool", None)) is not None:
        if num_blocks > bp.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        if bp.free_block_queue.num_free_blocks < num_blocks:
            pool.evict_until_free(num_blocks)
    return orig_new(bp, num_blocks)


def statetier_reset_block_pool(bp: BlockPool, orig_reset: Any) -> bool:
    if (pool := getattr(bp, "statetier_pool", None)) is not None:
        if bp.num_gpu_blocks - bp.get_num_free_blocks() == 1:
            pool.clear_all()
    return orig_reset(bp)


def statetier_update_block_refs(
    bp: BlockPool, op: Any, blocks: Any, materialize: bool, /, *args: Any, **kwargs: Any
) -> Any:
    ref = getattr(bp, "_statetier_ref_pool", None)
    pool = ref() if ref is not None else None
    if pool is None or not pool.qsa_blk_to_unit:
        return op(bp, blocks, *args, **kwargs)
    if materialize:
        blocks = list(blocks)
    owned = pool.qsa_blk_to_unit
    before: dict[int, tuple[KVCacheBlock, bool]] = {}
    for blk in blocks:
        if not blk.is_null and blk.block_id in owned and blk.block_id not in before:
            before[blk.block_id] = (blk, blk.ref_cnt == 1)
    res = op(bp, blocks, *args, **kwargs)
    if before:
        pool.on_qsa_blocks_ref_delta(before)
    return res


def statetier_allocate_slots(
    mgr: Any, orig_alloc: Any, req: Any, n_new: int, n_comp: int = 0, *a: Any, **kw: Any
) -> Any:
    coord = mgr.coordinator
    if (pool := getattr(coord, "statetier_pool", None)) is None:
        return orig_alloc(mgr, req, n_new, n_comp, *a, **kw)
    g = lambda idx, key, d=None: a[idx] if len(a) > idx else kw.get(key, d)
    st_unit = coord.statetier_try_pin_hit(req, n_comp) if n_comp > 0 else None
    new_comp, max_len = g(0, "new_computed_blocks"), mgr.max_model_len
    total_comp = min(req.num_computed_tokens + n_comp + g(2, "num_external_computed_tokens", 0), max_len)

    def _attempt() -> tuple[Any, list[Any]]:
        owners = coord.statetier_pin_hit_qsa_owners(new_comp) if new_comp is not None else []
        prev, coord._st_in_allocate_slots = coord._st_in_allocate_slots, True
        try:
            return orig_alloc(mgr, req, n_new, n_comp, *a, **kw), owners
        finally:
            coord._st_in_allocate_slots = prev
            for owner in owners:
                pool.unpin_unit(owner)

    try:
        res, owners = _attempt()
        if (
            res is None
            and owners
            and coord.statetier_evict_blocking_hit_owners(owners, new_comp, protected_unit=st_unit)
        ):
            res, _ = _attempt()
    except Exception:
        if st_unit is not None:
            coord.statetier_abort_hit(st_unit)
        raise
    if res is None:
        if st_unit is not None:
            coord.statetier_abort_hit(st_unit)
            if not g(7, "has_scheduled_reqs", True):
                cm = min(total_comp + n_new, max_len)
                cs = min(cm + g(1, "num_lookahead_tokens", 0), max_len)
                ekw = {"max_model_len": max_len, "num_encoder_tokens": g(4, "num_encoder_tokens", 0)}
                ekw |= {
                    "full_sequence_must_fit": g(5, "full_sequence_must_fit", False),
                    "reserved_blocks": g(6, "reserved_blocks", 0),
                }
                coord.statetier_evict_self_blocking_hit(st_unit, req, cm, cs, **ekw)
        return None
    if st_unit is not None:
        coord.statetier_emit_restore(req.request_id, st_unit)
    if not g(3, "delay_cache_blocks", False) and n_new > 0:
        end = total_comp + n_new
        coord.statetier_maybe_snapshot(req, step_end_tokens=end, num_tokens_to_cache=min(end, req.num_tokens))
    return res


def statetier_filter_manager_ops(
    manager: Any, *, preempted_req_ids: Iterable[str] | None = None, scheduled_req_ids: Any = None
) -> None:
    if (fn := getattr(manager.coordinator, "statetier_filter_pending_ops", None)) is not None:
        fn(preempted_req_ids=preempted_req_ids, scheduled_req_ids=scheduled_req_ids)


def statetier_take_manager_ops(manager: Any) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[Any]]:
    fn = getattr(manager.coordinator, "take_statetier_ops", None)
    return fn() if fn is not None else ([], [], [])


def statetier_unpin_manager_units(manager: Any, units: list[Any]) -> None:
    if (pool := getattr(manager.block_pool, "statetier_pool", None)) is not None:
        for unit in units:
            pool.unpin_unit(unit)


def _drain_deferred_unpins(sched: Any, *, force_unsequenced: bool = False) -> None:
    processed_st_seq = getattr(sched, "_st_processed_seq", 0)
    while getattr(sched, "deferred_statetier_unpins", None):
        st_seq, fence, _ = sched.deferred_statetier_unpins[0]
        if (not force_unsequenced and st_seq > processed_st_seq) or (
            sched.defer_block_free and fence > sched.processed_step_seq
        ):
            break
        _, _, units = sched.deferred_statetier_unpins.popleft()
        sched.kv_cache_manager.unpin_statetier_units(units)


def statetier_sched_init(sched: Any, orig_init: Any, *args: Any, **kwargs: Any) -> None:
    vllm_cfg = kwargs.get("vllm_config") if "vllm_config" in kwargs else (args[0] if args else None)
    if not is_statetier_supported_scheduler_cls(type(sched)):
        if (cache_cfg := getattr(vllm_cfg, "cache_config", None)) is not None:
            cache_cfg._statetier_scheduler_unsupported = True
    orig_init(sched, *args, **kwargs)
    coordinator = getattr(getattr(sched, "kv_cache_manager", None), "coordinator", None)
    if not isinstance(getattr(coordinator, "statetier_pool", None), StateTierPool):
        if is_statetier_enabled(sched.vllm_config):
            set_statetier_active(sched.cache_config, False)
        return
    set_statetier_active(sched.cache_config, True)
    sched.deferred_statetier_unpins = deque()
    sched._st_sched_seq = sched._st_processed_seq = 0
    if sched.has_mamba_layers:
        sched.need_mamba_block_aligned_split = True
        sched.mamba_has_prefill_checkpoint_blocks = False
        sched.mamba_prefill_checkpoint_alignment = None


def statetier_sched_schedule(sched: Any, orig_sched: Any, *args: Any, **kwargs: Any) -> Any:
    out = orig_sched(sched, *args, **kwargs)
    if not hasattr(sched, "deferred_statetier_unpins"):
        return out
    if (filter_fn := getattr(sched.kv_cache_manager, "filter_statetier_ops", None)) is not None:
        filter_fn(
            preempted_req_ids=getattr(out, "preempted_req_ids", None),
            scheduled_req_ids=getattr(out, "num_scheduled_tokens", None),
        )
    if (take_fn := getattr(sched.kv_cache_manager, "take_statetier_ops", None)) is not None:
        restores, snapshots, pinned = take_fn()
        if pinned:
            sched._st_sched_seq += 1
            out._statetier_step_seq = sched._st_sched_seq
            fence = sched.sched_step_seq if (sched.defer_block_free and out.total_num_scheduled_tokens > 0) else 0
            sched.deferred_statetier_unpins.append((sched._st_sched_seq, fence, pinned))
        if restores:
            out.statetier_restores = restores
        if snapshots:
            out.statetier_snapshots = snapshots
    return out


def statetier_sched_update(sched: Any, orig_update: Any, *args: Any, **kwargs: Any) -> Any:
    res = orig_update(sched, *args, **kwargs)
    scheduler_output = args[0] if args else kwargs.get("scheduler_output")
    if scheduler_output is not None:
        st_seq = getattr(scheduler_output, "_statetier_step_seq", 0)
        if st_seq > getattr(sched, "_st_processed_seq", 0):
            sched._st_processed_seq = st_seq
    _drain_deferred_unpins(sched, force_unsequenced=scheduler_output is None)
    return res


def statetier_sched_reset(
    sched: Any, orig_reset: Any, reset_running_requests: bool = False, *args: Any, **kwargs: Any
) -> Any:
    if getattr(sched, "deferred_statetier_unpins", None) and (reset_running_requests or not sched.running):
        _drain_deferred_unpins(sched, force_unsequenced=True)
    return orig_reset(sched, reset_running_requests, *args, **kwargs)
