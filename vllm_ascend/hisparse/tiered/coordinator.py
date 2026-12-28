# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Role-tiered residency policy for HiSparse on Ascend.

Core's coordinator tracks one pin state per page and releases every
host-synced page of a request at once, whatever the layer. With leaders and
followers in separate device groups, the pages are tracked per residency
class and released in three stages: level 1 keeps every page pinned, level 2
releases the follower pages once the request reads host or outgrows its
admission window, and level 3 releases leader pages too, on demand and only
until the pool holds a reserve for the next prefill chunk. Followers always
go first: they are released first, so their blocks sit ahead in the pool's
free queue.

Everything Core does outside the residency policy (host publication, page
transfers, imports, row mirrors) is inherited unchanged.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.hisparse.coordinator import (
    HiSparseCoordinator,
    _HiSparseRequestState,
    _PendingTransfer,
)
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES, HiSparsePageTransfer, HiSparseResidencyUpdate
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.hisparse.tiered.spec import (
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_LEADER_CLASS,
    HiSparseResidencyClass,
    hisparse_residency_class,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager


# The pool reuses released blocks oldest first, so pages are always released
# in this order: follower pages become evictable before leader pages.
_RELEASE_ORDER = (HISPARSE_FOLLOWER_CLASS, HISPARSE_LEADER_CLASS)


@dataclass(slots=True)
class _ClassPages:
    """Pin state of one request's pages for one residency class."""

    pinned_host_synced_pages: set[int] = field(default_factory=set)
    released_pages: set[int] = field(default_factory=set)
    # Pages whose blocks every group of the class has lost to the pool.
    evicted_pages: set[int] = field(default_factory=set)
    # The worker holds this class's residency for every page below
    # synced_pages, except the stale pages changed since it was sent.
    synced_pages: int = 0
    stale_pages: set[int] = field(default_factory=set)


@dataclass(slots=True)
class AscendRequestState(_HiSparseRequestState):
    """Core's per-request bookkeeping with the pin state per residency class.

    The host copy of a page is shared by every class, while pinning is
    tracked per class in ``classes`` so follower pages can be released before
    leader pages; Core's flat sets stay unused. ``level`` is how far the
    request has been demoted under memory pressure; it only grows: 1 keeps
    every host-synced page pinned, 2 releases the follower class, 3 releases
    both classes.
    """

    classes: dict[HiSparseResidencyClass, _ClassPages] = field(
        default_factory=lambda: {HISPARSE_LEADER_CLASS: _ClassPages()}
    )
    level: int = 1
    logged_level: int = 0
    # Soft pin: a pinned request's leader pages are released only after every
    # unpinned request's (and then oldest-scheduled first). Pinning is a
    # release priority, never a hold: a pinned page still leaves when nothing
    # else is left, so the pool can always satisfy the next allocation.
    leader_pin: bool = True
    last_scheduled_step: int = 0

    def class_pages(self, name: HiSparseResidencyClass) -> _ClassPages:
        pages = self.classes.get(name)
        if pages is None:
            pages = self.classes[name] = _ClassPages()
        return pages


class AscendHiSparseCoordinator(HiSparseCoordinator):
    """Core's coordinator with per-class page tracking and staged release."""

    # Core's attribute, typed for the methods that read it.
    _sized_import: tuple[str, int] | None

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        managers: tuple[SingleTypeKVCacheManager, ...],
        max_model_len: int,
        *,
        num_reprefillable_tokens: int,
        leader_watermark_ratio: float = 0.5,
        leader_pin: bool = True,
        leader_pin_budget: int = 0,
    ) -> None:
        super().__init__(
            kv_cache_config,
            managers,
            max_model_len,
            num_reprefillable_tokens=num_reprefillable_tokens,
        )
        # Device and hot groups by the index-sharing role of their layers; a
        # layout without followers has leaders only.
        self.device_managers_by_class: dict[HiSparseResidencyClass, list[HiSparseDeviceManager]] = {
            HISPARSE_LEADER_CLASS: [],
            HISPARSE_FOLLOWER_CLASS: [],
        }
        self.hot_managers_by_class: dict[HiSparseResidencyClass, list[HiSparseHotManager]] = {
            HISPARSE_LEADER_CLASS: [],
            HISPARSE_FOLLOWER_CLASS: [],
        }
        self._manager_classes: dict[int, HiSparseResidencyClass] = {}
        for group, manager in zip(kv_cache_config.kv_cache_groups, managers, strict=True):
            if isinstance(manager, (HiSparseDeviceManager, HiSparseHotManager)):
                residency_class = hisparse_residency_class(group)
                if isinstance(manager, HiSparseDeviceManager):
                    self.device_managers_by_class[residency_class].append(manager)
                    self._manager_classes[id(manager)] = residency_class
                else:
                    self.hot_managers_by_class[residency_class].append(manager)
        self.follower_resident_managers = tuple(self.device_managers_by_class[HISPARSE_FOLLOWER_CLASS])
        # Position of each manager in a transfer's device blocks (Core writes
        # one per device group, in ``device_managers`` order).
        self._manager_index = {id(manager): index for index, manager in enumerate(self.device_managers)}
        self.leader_watermark = 0
        self.leader_reserve = 0
        self.has_followers = bool(self.device_managers_by_class[HISPARSE_FOLLOWER_CLASS])
        if self.device_managers:
            hot_cost = sum(manager.blocks_per_request for manager in self.hot_managers)
            # Leader pages are released only once the pool runs this low after
            # the followers' pages have been released. A chunked prefill
            # allocates a whole chunk before it can release anything, so the
            # floor keeps one chunk allocatable while leaders stay on device.
            chunk_pages = max(manager.max_admission_blocks_per_request for manager in self.device_managers)
            chunk_need = (
                chunk_pages * (len(self.device_managers) + 1)
                if chunk_pages * self.device_managers[0].block_size < max_model_len
                else 0
            )
            self.leader_watermark = max(
                hot_cost,
                int(self.read_from_host_watermark * leader_watermark_ratio),
                min(chunk_need, self.read_from_host_watermark),
            )
            # Once leaders are released too, they are released on demand and
            # only until the pool holds this many free blocks, so the next
            # chunk stays allocatable while every leader page the pool has not
            # needed yet stays on device.
            self.leader_reserve = max(chunk_need, self.read_from_host_watermark)
            # Soft pin budget (blocks): leader pages pinned for all requests
            # together may not exceed the pool minus the leader reserve, so
            # followers' hot buffers and the next chunk stay allocatable. A
            # request whose leader pages do not fit is admitted unpinned: it
            # reads its leaders from host first under pressure (full resolver
            # path), the pinned ones keep their leaders on the device.
            self.leader_pin_enabled = leader_pin
            self.leader_pin_budget = leader_pin_budget
            # The pool's block count as the scheduler sized it (the same number
            # the read-from-host watermark uses): the first device manager's
            # ``block_pool`` may be a per-group or host-side view in PD, whose
            # ``blocks`` is not the shared slab.
            self._leader_pin_budget_resolved = self.leader_pin_budget > 0
            self._step_counter = 0
            if self.leader_watermark == self.read_from_host_watermark:
                # The hot buffers alone cost as much as the pool's 10% margin:
                # levels 2 and 3 then start in the same step, and followers
                # still go first only because they are released first.
                logger.info(
                    "HiSparse leader watermark equals the transition watermark "
                    "(%d blocks): the hot buffers cost %d blocks; follower-first "
                    "demotion relies on unpin order alone in this pool.",
                    self.leader_watermark,
                    hot_cost,
                )
        # Requests whose device pages of a class were all non-null when last
        # scanned; pages only become null at admission or import (before the
        # first scan) and when the pool evicts a released page.
        self._on_device_requests: dict[HiSparseResidencyClass, set[str]] = {
            HISPARSE_LEADER_CLASS: set(),
            HISPARSE_FOLLOWER_CLASS: set(),
        }
        # The set above is only valid while no block was evicted: a page can
        # be released (no reader) and then evicted without a reader callback.
        # Bump this epoch on every eviction and revalidate cached requests.
        self._eviction_epoch = 0
        self._on_device_epoch: dict[HiSparseResidencyClass, dict[str, int]] = {
            HISPARSE_LEADER_CLASS: {},
            HISPARSE_FOLLOWER_CLASS: {},
        }
        # Published host block hash -> per class, GPU copies of that page.
        self.gpu_copies: dict[BlockHashWithGroupId, dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]]] = {}
        # Released GPU block id -> (request, page, manager) triples still reading it.
        self._gpu_copy_readers: dict[int, tuple[tuple[str, int, HiSparseDeviceManager], ...]] = {}
        # The per-class answer behind the last ``all_context_pages_on_device``,
        # read by the scheduler's metadata for the worker's per-class marking.
        self.last_pages_on_device_by_class: dict[HiSparseResidencyClass, bool] = {}

    def _get_request_state(self, request_id: str) -> AscendRequestState:
        state = self.request_states.get(request_id)
        if state is None:
            # Every class the layout has, so bookkeeping never has to test
            # for a missing entry.
            state = AscendRequestState(
                classes={
                    residency_class: _ClassPages()
                    for residency_class, managers in (self.device_managers_by_class.items())
                    if managers
                }
            )
            self.request_states[request_id] = state
        return state

    def record_host_prefix_hit(self, request_id: str, num_host_pages: int) -> None:
        """Account for a prefix hit on host pages the request now references."""
        for on_device in self._on_device_requests.values():
            on_device.discard(request_id)
        if not self.device_managers or self.host_manager is None:
            return
        host_blocks = self.host_manager.req_to_blocks.get(request_id, ())
        num_host_pages = min(num_host_pages, len(host_blocks))
        if num_host_pages == 0:
            return
        state = self._get_request_state(request_id)
        state.host_synced_pages.update(range(num_host_pages))
        state.num_host_synced_prefix_pages = max(num_host_pages, state.num_host_synced_prefix_pages)
        # Reviving pins copies out of the free pool, so it must wait until the
        # allocation admission counted on has run (see update_residency).
        state.pages_to_revive = max(state.pages_to_revive, num_host_pages)
        state.gpu_copies_recorded_up_to = max(state.gpu_copies_recorded_up_to, num_host_pages)
        # The host prefix is read from host for every class, as with a full
        # demotion; revived copies stay readable until the pool reuses them.
        state.level = 3

    def _revive_gpu_copies(
        self,
        request_id: str,
        state: AscendRequestState,
        host_blocks: Sequence[KVCacheBlock],
    ) -> None:
        """Point null prefix pages at readable GPU copies of their contents.

        Runs after the hit length is fully reconciled, so copy hits and misses
        can be scattered per page and per class without affecting the prefix
        hit.
        """
        if not self.gpu_copies:
            return
        copies: dict[int, dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]]] = {}
        for host_idx, host_block in enumerate(host_blocks):
            if host_block.is_null or host_block.block_hash is None:
                continue
            class_gpu_copies = self.gpu_copies.get(host_block.block_hash)
            if class_gpu_copies is not None:
                copies[host_idx] = class_gpu_copies
        if not copies:
            return
        revived: list[KVCacheBlock] = []
        for residency_class, managers in self.device_managers_by_class.items():
            if not managers:
                continue
            present = [h for h in copies if residency_class in copies[h]]
            if not present:
                continue
            pages = state.class_pages(residency_class)
            for i, manager in enumerate(managers):
                column = [copies[h][residency_class][i] for h in present]
                for host_idx, block in manager.revive_device_pages(request_id, present, column):
                    revived.append(block)
                    if i == 0:
                        pages.pinned_host_synced_pages.add(host_idx)
                        pages.evicted_pages.discard(host_idx)
                        if host_idx < pages.synced_pages:
                            pages.stale_pages.add(host_idx)
        self.gpu_pool.touch(revived)

    def _class_copies(
        self, request_id: str, pages: Sequence[int], slot: int
    ) -> dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]]:
        """The device blocks of ``pages[slot]`` per class whose groups all
        still hold the page."""
        copies: dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]] = {}
        for residency_class, managers in self.device_managers_by_class.items():
            if not managers:
                continue
            blocks = tuple(manager.get_residency_pages(request_id, pages)[slot] for manager in managers)
            if not any(block.is_null for block in blocks):
                copies[residency_class] = blocks
        return copies

    def _record_gpu_copies(self, request_id: str, num_computed_tokens: int) -> None:
        """Index the GPU copies of just-published host pages for later hits."""
        if not self.device_managers:
            return
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if not host_blocks:
            return
        state = self._get_request_state(request_id)
        num_host_pages = min(num_computed_tokens // self.host_manager.block_size, len(host_blocks))
        if state.gpu_copies_recorded_up_to >= num_host_pages:
            return
        num_pages = min(num_host_pages, self._num_device_pages(request_id))
        pages = [
            host_idx
            for host_idx in range(state.gpu_copies_recorded_up_to, num_pages)
            if host_idx not in state.in_flight_transfers
        ]
        for slot, host_idx in enumerate(pages):
            self._store_gpu_copy(host_blocks[host_idx], self._class_copies(request_id, pages, slot))
        state.gpu_copies_recorded_up_to = max(state.gpu_copies_recorded_up_to, num_host_pages)

    def _record_gpu_copy(self, request_id: str, page_idx: int, host_block: KVCacheBlock) -> None:
        if page_idx >= self._num_device_pages(request_id):
            return
        self._store_gpu_copy(host_block, self._class_copies(request_id, (page_idx,), 0))

    def _store_gpu_copy(
        self,
        host_block: KVCacheBlock,
        copies: dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]],
    ) -> None:
        if host_block.is_null or host_block.block_hash is None or not copies:
            return
        self._drop_gpu_copy(host_block.block_hash)
        self.gpu_copies[host_block.block_hash] = copies
        for class_blocks in copies.values():
            for block in class_blocks:
                self._gpu_copy_by_block[block.block_id] = host_block.block_hash

    def _drop_gpu_copy(self, host_hash: BlockHashWithGroupId) -> None:
        copies = self.gpu_copies.pop(host_hash, None)
        if copies is None:
            return
        for blocks in copies.values():
            for block in blocks:
                self._gpu_copy_by_block.pop(block.block_id, None)

    def _can_read_from_host(self, request_id: str, residency_class: HiSparseResidencyClass) -> bool:
        """Whether a class's device pages may be dropped under the request."""
        managers = self.hot_managers_by_class[residency_class]
        return bool(managers) and all(manager.has_hot_buffer(request_id) for manager in managers)

    def _require_hot(self, request_id: str, residency_class: HiSparseResidencyClass):
        for manager in self.hot_managers_by_class[residency_class]:
            manager.request_hot_buffer(request_id)

    def _release_readable_classes(self, request_id: str, state: AscendRequestState) -> None:
        """Release the clean pages of every class that already reads host.

        With a follower class, leader pages are released only on demand (see
        ``_release_leaders_on_demand``), whatever hot buffer they hold.
        """
        classes = _RELEASE_ORDER if not self.has_followers else _RELEASE_ORDER[:1]
        for residency_class in classes:
            if self._can_read_from_host(request_id, residency_class):
                self._release_host_synced_pages(request_id, state, residency_class)

    def _release_leaders_on_demand(self) -> None:
        """Release leader pages of demoted requests until the pool holds the
        leader reserve.

        Released blocks join the free queue behind the follower blocks released
        earlier, so the pool still takes followers first; a leader page leaves
        the GPU only when the pool has used up every follower page it could.
        Follower pages still on device and pinned count as free: the current
        prefill chunk's and the copies in flight, they release their blocks
        within a step or two, and a leader released ahead of them would sit
        in the queue first. The request may then sit out a step until its
        copies complete. Runs every step, so a request that cannot be
        scheduled for lack of blocks still gets its leaders released.
        """
        assert self.gpu_pool is not None
        if not self.has_followers:
            return
        follower_blocks = len(self.device_managers_by_class[HISPARSE_FOLLOWER_CLASS])
        self._unpin_over_budget()
        candidates = [
            (request_id, state)
            for request_id, state in self.request_states.items()
            if state.level >= 3 and self._can_read_from_host(request_id, HISPARSE_LEADER_CLASS)
        ]
        # Soft pin order: unpinned requests first, then the least recently
        # scheduled; pinned leaders go last, oldest first. Each request still
        # releases only until the pool holds the reserve.
        candidates.sort(key=lambda item: (item[1].leader_pin, item[1].last_scheduled_step))
        # Two passes: drain every unpinned request's leaders first; a pinned
        # leader leaves only when the unpinned ones cannot restore the
        # reserve, oldest-scheduled first. Without the split, the recurring
        # pressure of a long prefill would spread the eviction over every
        # request each step (pages still being written are not releasable,
        # so the loop always moved on to the next request).
        for pinned_pass in (False, True):
            for request_id, state in candidates:
                if state.leader_pin != pinned_pass:
                    continue
                if self.gpu_pool.get_num_free_blocks() >= self.leader_reserve:
                    return
                soon_free = self._device_pinned_pages(request_id, state, HISPARSE_FOLLOWER_CLASS)
                self._release_leader_pages_until(request_id, state, self.leader_reserve - soon_free * follower_blocks)

    def _pinned_leader_blocks(self, skip: AscendRequestState | None = None) -> int:
        leader_blocks = max(1, len(self.device_managers_by_class[HISPARSE_LEADER_CLASS]))
        return leader_blocks * sum(
            len(other.class_pages(HISPARSE_LEADER_CLASS).pinned_host_synced_pages)
            for other in self.request_states.values()
            if other is not skip and other.leader_pin
        )

    def _resolve_pin_budget(self) -> None:
        """Resolve the pin budget once the pool exists. Imported (PD) requests
        jump to level 3 and never call ``_leader_pin_fits``, so every user
        resolves it: BlockPool.num_gpu_blocks is the scheduler-sized shared
        slab (one entry per block plus the null block); neither the first
        device manager's ``block_pool.blocks`` nor ``kv_cache_config.
        num_blocks`` is that number in PD."""
        if self._leader_pin_budget_resolved:
            return
        assert self.gpu_pool is not None
        pool_blocks = int(getattr(self.gpu_pool, "num_gpu_blocks", 0) or 0)
        self.leader_pin_budget = max(0, pool_blocks - 1 - self.leader_reserve)
        self._leader_pin_budget_resolved = True
        logger.info(
            "HiSparse leader pin: budget %d blocks (pool %d, leader reserve %d).",
            self.leader_pin_budget,
            pool_blocks,
            self.leader_reserve,
        )

    def _unpin_over_budget(self) -> None:
        """Leader pages grow with every prefill chunk, so a request admitted
        within the budget can outgrow it later. Whenever the pinned leaders
        exceed the budget, unpin the earliest-admitted requests until they
        fit: those release their leaders first, the rest keep theirs on the device."""
        if not self.leader_pin_enabled:
            return
        self._resolve_pin_budget()
        over = self._pinned_leader_blocks() - self.leader_pin_budget
        if over <= 0:
            return
        leader_blocks = max(1, len(self.device_managers_by_class[HISPARSE_LEADER_CLASS]))
        for request_id, state in self.request_states.items():
            if not state.leader_pin:
                continue
            pages = len(state.class_pages(HISPARSE_LEADER_CLASS).pinned_host_synced_pages)
            state.leader_pin = False
            over -= leader_blocks * pages
            logger.info(
                "HiSparse leader pin: unpinning %s (%d leader pages, %d blocks over budget %d).",
                request_id,
                pages,
                over + leader_blocks * pages,
                self.leader_pin_budget,
            )
            if over <= 0:
                break

    def _leader_pin_fits(self, state: AscendRequestState) -> bool:
        """Whether pinning this request's leader pages keeps every pinned
        leader within the budget (``False`` when the pin is disabled)."""
        if not self.leader_pin_enabled:
            return False
        self._resolve_pin_budget()
        # Pages are pinned per class but the pool hands out one block per
        # device group per page: count blocks, not pages.
        leader_blocks = max(1, len(self.device_managers_by_class[HISPARSE_LEADER_CLASS]))
        pinned = self._pinned_leader_blocks(skip=state)
        mine = leader_blocks * len(state.class_pages(HISPARSE_LEADER_CLASS).pinned_host_synced_pages)
        if pinned + mine > self.leader_pin_budget:
            logger.info(
                "HiSparse leader pin: %d pinned + %d blocks exceed the %d-block budget; "
                "the request's leader pages release first under pressure.",
                pinned,
                mine,
                self.leader_pin_budget,
            )
            return False
        return True

    def _fills_admission_window(self, request_id: str, residency_class: HiSparseResidencyClass) -> bool:
        """Whether the request holds the device pages admission reserved.

        Admission caps a request's device pages at the in-flight window,
        assuming older pages move to host; keeping them pinned past it lets a
        chunked prefill outgrow the pool it was admitted into.
        """
        return any(
            len(manager.req_to_blocks.get(request_id, ())) >= manager.max_admission_blocks_per_request
            for manager in self.device_managers_by_class[residency_class]
        )

    def _iter_releasable_pages(
        self,
        request_id: str,
        state: AscendRequestState,
        page_indices: Iterable[int],
        residency_class: HiSparseResidencyClass,
    ) -> Iterator[tuple[int, tuple[tuple[HiSparseDeviceManager, KVCacheBlock], ...]]]:
        """Select complete, host-synced pages of a class outside the active tail."""
        managers = self.device_managers_by_class[residency_class]
        num_releasable = self._num_device_pages(request_id) - ACTIVE_TAIL_PAGES
        pages = [
            page_idx
            for page_idx in page_indices
            if page_idx < num_releasable
            and page_idx not in state.in_flight_transfers
            and page_idx in state.host_synced_pages
        ]
        if not pages or not managers:
            return
        columns = [manager.get_residency_pages(request_id, pages) for manager in managers]
        null_slots = {slot for column in columns for slot, block in enumerate(column) if block.is_null}
        for slot, blocks in enumerate(zip(*columns)):
            if slot not in null_slots:
                yield pages[slot], tuple(zip(managers, blocks))

    def _release_pages(
        self,
        request_id: str,
        state: AscendRequestState,
        page_indices: Iterable[int],
        residency_class: HiSparseResidencyClass,
    ) -> int:
        """Release the pages' device blocks of a class to the pool, in the
        given order; returns how many pages were released."""
        readers = self._gpu_copy_readers
        released_pages: list[int] = []
        released: list[KVCacheBlock] = []
        for page_idx, manager_blocks in self._iter_releasable_pages(request_id, state, page_indices, residency_class):
            for manager, block in manager_blocks:
                single = ((request_id, page_idx, manager),)
                current = readers.get(block.block_id)
                readers[block.block_id] = single if current is None else current + single
                released.append(block)
            released_pages.append(page_idx)
        if released:
            pages = state.class_pages(residency_class)
            pages.pinned_host_synced_pages.difference_update(released_pages)
            pages.released_pages.update(released_pages)
            self.gpu_pool.unpin_blocks(released, self._eviction_watcher)
        return len(released_pages)

    def _release_page(
        self,
        request_id: str,
        state: AscendRequestState,
        page_idx: int,
        residency_class: HiSparseResidencyClass,
    ) -> bool:
        return self._release_pages(request_id, state, (page_idx,), residency_class) == 1

    def _release_host_synced_pages(
        self,
        request_id: str,
        state: AscendRequestState,
        residency_class: HiSparseResidencyClass,
    ) -> None:
        # Tail first, so a prefix loses its tail pages before its head.
        pinned = state.class_pages(residency_class).pinned_host_synced_pages
        if pinned:
            self._release_pages(request_id, state, sorted(pinned, reverse=True), residency_class)

    def _device_pinned_pages(
        self,
        request_id: str,
        state: AscendRequestState,
        residency_class: HiSparseResidencyClass,
    ) -> int:
        """Pages of a class still held on the GPU and not released yet. The
        active tail is left out: it stays on device."""
        managers = self.device_managers_by_class[residency_class]
        if not managers:
            return 0
        pages = state.class_pages(residency_class)
        num_pages = len(managers[0].req_to_blocks.get(request_id, ()))
        return max(
            num_pages - ACTIVE_TAIL_PAGES - len(pages.released_pages) - len(pages.evicted_pages),
            0,
        )

    def _on_block_evicted(self, block: KVCacheBlock) -> None:
        self._eviction_epoch += 1
        host_hash = self._gpu_copy_by_block.get(block.block_id)
        if host_hash is not None:
            self._drop_gpu_copy(host_hash)
        for request_id, page_idx, manager in self._gpu_copy_readers.pop(block.block_id, ()):
            self._unmap_evicted_page(request_id, page_idx, manager)

    def _discard_gpu_copy_reader(
        self,
        block_id: int,
        reader: tuple[str, int, HiSparseDeviceManager],
    ) -> None:
        readers = self._gpu_copy_readers.get(block_id)
        if readers is None or reader not in readers:
            return
        remaining = tuple(r for r in readers if r != reader)
        if remaining:
            self._gpu_copy_readers[block_id] = remaining
        else:
            del self._gpu_copy_readers[block_id]

    def _unmap_evicted_page(
        self,
        request_id: str,
        page_idx: int,
        manager: HiSparseDeviceManager,
    ) -> None:
        """Stop reading a page of ``manager``'s class from the GPU."""
        residency_class = self._manager_classes[id(manager)]
        self._on_device_requests[residency_class].discard(request_id)
        state = self.request_states.get(request_id)
        if state is None:
            return
        block = manager.drop_device_page(request_id, page_idx)
        if block is not None:
            self._discard_gpu_copy_reader(block.block_id, (request_id, page_idx, manager))
        pages = state.class_pages(residency_class)
        if all(
            other.get_device_page(request_id, page_idx) is None
            for other in self.device_managers_by_class[residency_class]
        ):
            pages.released_pages.discard(page_idx)
            pages.evicted_pages.add(page_idx)
        if page_idx < pages.synced_pages:
            pages.stale_pages.add(page_idx)
        self._require_hot(request_id, residency_class)

    def get_num_releasable_blocks(self, request_id: str) -> int:
        """Host-synced device blocks a hot-first allocation can release immediately."""
        state = self.request_states.get(request_id)
        if state is None:
            return 0
        return sum(
            block.ref_cnt == 1
            for residency_class, pages in state.classes.items()
            for _, blocks in self._iter_releasable_pages(
                request_id, state, pages.pinned_host_synced_pages, residency_class
            )
            for _, block in blocks
        )

    def try_preallocate_hot(self, request_id: str, shortfall: int, available: int) -> bool:
        """Fund this allocation only if the hot buffer fits and releasing covers
        the shortfall."""
        if not self.device_managers:
            return False
        upfront = 0
        for manager in self.hot_managers:
            missing = manager.get_num_required_blocks(request_id)
            upfront += missing
            # A running request's ordinary estimate counts its hot buffer only
            # after it has been requested. Charge any additional hot groups here.
            if request_id not in manager.hot_buffer_requests:
                shortfall += missing
        if not upfront or upfront > available:
            return False
        if self.get_num_releasable_blocks(request_id) < shortfall:
            return False
        for manager in self.hot_managers:
            manager.preallocate(request_id)
        self.update_residency(request_id)
        # The residency update releases follower pages only; the leader pages
        # the allocation needs are released here, tail first. Releasing a
        # page whose block is shared frees nothing, so the pool, not the page
        # count, says when to stop; the request waits when its pages cannot
        # cover the shortfall after all.
        target_free = shortfall + available - upfront
        self._release_leader_pages_until(request_id, self.request_states[request_id], target_free)
        return self.gpu_pool.get_num_free_blocks() >= target_free

    def _release_leader_pages_until(self, request_id: str, state: AscendRequestState, target_free: int) -> None:
        """Release a request's leader pages, tail first, until the pool holds
        ``target_free`` free blocks."""
        if not self._can_read_from_host(request_id, HISPARSE_LEADER_CLASS):
            return
        pages = state.class_pages(HISPARSE_LEADER_CLASS)
        assert self.gpu_pool is not None
        for page_idx in sorted(pages.pinned_host_synced_pages, reverse=True):
            if self.gpu_pool.get_num_free_blocks() >= target_free:
                break
            self._release_page(request_id, state, page_idx, HISPARSE_LEADER_CLASS)

    def update_residency(self, request_id: str) -> None:
        """Per-step residency policy for a scheduled request.

        A request demoted past a class releases that class's host-synced sealed
        pages to the pool as soon as it can read them from host. Followers go
        first once the shared pool runs low or the request outgrows the
        window admission reserved for them; leaders follow when the pool runs
        lower still. Pages remain pinned until the hot buffer a class needs is
        allocated on a subsequent scheduling pass. A model without followers
        skips the middle level.
        """
        if not self.device_managers:
            return
        state = self._get_request_state(request_id)
        state.last_scheduled_step = self._step_counter
        self._revive_pending_gpu_copies(request_id, state)
        assert self.gpu_pool is not None
        free_blocks = self.gpu_pool.get_num_free_blocks()
        if state.level == 1:
            # The pool still has room: keep every page pinned unless the
            # request holds more pages than admission reserved for it. A hot
            # region another path asked for still releases its class.
            window_class = HISPARSE_FOLLOWER_CLASS if self.has_followers else HISPARSE_LEADER_CLASS
            if free_blocks >= self.read_from_host_watermark and not self._fills_admission_window(
                request_id, window_class
            ):
                self._release_readable_classes(request_id, state)
                self._log_residency(state, request_id, free_blocks)
                return
            state.level = 2 if self.has_followers else 3
            if self.has_followers:
                state.leader_pin = self._leader_pin_fits(state)
        if state.level == 2:
            if not self._can_read_from_host(request_id, HISPARSE_FOLLOWER_CLASS):
                self._require_hot(request_id, HISPARSE_FOLLOWER_CLASS)
                return
            self._release_host_synced_pages(request_id, state, HISPARSE_FOLLOWER_CLASS)
            # Leaders may hold pages past the admission window: that is the
            # memory this level trades for latency, bounded by the pool.
            if free_blocks >= self.leader_watermark:
                self._log_residency(state, request_id, free_blocks)
                return
            state.level = 3
        if not self._can_read_from_host(request_id, HISPARSE_LEADER_CLASS):
            self._require_hot(request_id, HISPARSE_LEADER_CLASS)
            return
        if not self.has_followers:
            self._release_host_synced_pages(request_id, state, HISPARSE_LEADER_CLASS)
        self._release_host_synced_pages(request_id, state, HISPARSE_FOLLOWER_CLASS)
        self._log_residency(state, request_id, free_blocks)

    def _log_eviction(self, request_id: str, state: AscendRequestState) -> None:
        """Report, once a request leaves, how many of its pages the pool took
        back per residency class. One line per request; not on the hot path."""
        total = len(state.host_synced_pages)
        parts = []
        for residency_class in (HISPARSE_LEADER_CLASS, HISPARSE_FOLLOWER_CLASS):
            if not self.device_managers_by_class[residency_class]:
                continue
            evicted = len(state.class_pages(residency_class).evicted_pages)
            share = 100 * evicted / total if total else 0.0
            parts.append(f"{residency_class} {evicted}/{total} ({share:.0f}%)")
        logger.info(
            "HiSparse request %s: %d pages, evicted %s, host-only %s, level %d",
            request_id,
            total,
            ", ".join(parts),
            self._host_only_pages(state),
            state.level,
        )

    @staticmethod
    def _host_only_pages(state: AscendRequestState) -> int:
        """Pages that never had a device copy in this engine: an import lands
        in the host tier and only the pages the pool had room for are promoted.
        Like an evicted page they are read from host, but no eviction counted
        them, so a decode-only engine shows its offload here rather than in
        the eviction counts."""
        if not state.classes:
            return len(state.host_synced_pages)
        on_device: set[int] = set()
        for pages in state.classes.values():
            on_device.update(pages.pinned_host_synced_pages, pages.released_pages)
        return len(state.host_synced_pages - on_device)

    def _log_residency(self, state: AscendRequestState, request_id: str, free_blocks: int) -> None:
        """Report a request's level and per-class page pin state when its
        level changes.

        Pinned pages hold their block; released pages are host-synced and released
        but stay readable until the pool reuses them.
        """
        if state.level == state.logged_level:
            return
        state.logged_level = state.level
        classes = " ".join(
            f"{name} {len(pages.pinned_host_synced_pages)}p/{len(pages.released_pages)}r/{len(pages.evicted_pages)}x"
            for name, pages in state.classes.items()
        )
        logger.info(
            "HiSparse residency of %s: level %d%s, %d pages (%s), host-only %d, pool free %d",
            request_id,
            state.level,
            "" if state.leader_pin else " (leader unpinned)",
            len(state.host_synced_pages),
            classes,
            self._host_only_pages(state),
            free_blocks,
        )

    def advance_scheduled(self, requests: Iterable[tuple[str, int]]) -> None:
        """Run the per-step residency work for each scheduled request.

        `requests` pairs a request id with the number of tokens computed
        once the step completes. Multi-module MTP may still rewrite the last
        `num_reprefillable_tokens`, so they are not written back yet.
        """
        if not self.device_managers:
            return
        self._release_leaders_on_demand()
        for request_id, num_tokens in requests:
            self.plan_write_backs(request_id, max(0, num_tokens - self.num_reprefillable_tokens))
            self.update_residency(request_id)

    def record_pending_host_import(self, request_id: str, num_tokens: int) -> None:
        """Note a prefix an external load is populating in host pages."""
        for on_device in self._on_device_requests.values():
            on_device.discard(request_id)
        self._pending_import_tokens[request_id] = num_tokens
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._import_pages[request_id] = self._sized_import[1]
        self._sized_import = None

    def finish_host_import(self, request_id: str, *, failed: bool, restore: bool = True) -> None:
        """Publish externally populated host pages after connector completion.

        Without `restore`, the import was cancelled: its host prefix is still
        published, but nothing is restored to the GPU.
        """
        num_computed_tokens = self._pending_import_tokens.pop(request_id, None)
        if num_computed_tokens is None or failed or not self.device_managers:
            return
        block_size = self.device_managers[0].block_size
        num_pages = num_computed_tokens // block_size
        state = self._get_request_state(request_id)
        state.host_synced_pages = set(range(num_pages))
        state.num_host_synced_prefix_pages = num_pages
        if not restore:
            # Skip these pages when indexing GPU copies: their landing blocks
            # were never filled.
            state.gpu_copies_recorded_up_to = max(state.gpu_copies_recorded_up_to, num_pages)
            self._drop_unfilled_import_pages(request_id, num_pages)
        elif num_computed_tokens:
            # A local prefix hit's surviving GPU copies cost no copy, so revive
            # them before promoting the rest.
            self._revive_pending_gpu_copies(request_id, state)
            tail_page = (num_computed_tokens - 1) // block_size
            pages = (tail_page, *self._promote_imported_pages(request_id, tail_page))
            self._plan_page_transfers(request_id, pages, budget=len(pages), is_restore=True)
        # Imported pages are host-only for every class, as with a full
        # demotion.
        state.level = 3
        self._publish_if_host_synced(request_id)

    def _drop_unfilled_import_pages(self, request_id: str, num_pages: int) -> None:
        """Point the pages of an import that neither a revive nor a promotion
        backs with a filled GPU copy at the null block.

        Only a cancelled import (``restore=False``) lands pages without a
        restore: its landing blocks are never filled, and a non-null landing
        block sends the class down the device-only attention path. A restored
        import is left alone: its revived pages (a local prefix hit's surviving
        GPU copies) live in the per-class pinned sets, not in Core's flat set,
        so a drop here would null them and cost the request its resident
        leaders."""
        state = self._get_request_state(request_id)
        keep = set(state.in_flight_transfers)
        garbage = [page_idx for page_idx in range(num_pages) if page_idx not in keep]
        if not garbage:
            return
        for manager in self.device_managers:
            row = manager.get_residency_row(request_id)
            landing = [page_idx for page_idx in garbage if page_idx < len(row) and not row[page_idx].is_null]
            if landing:
                manager.drop_device_pages(request_id, landing)
                for class_pages in state.classes.values():
                    class_pages.pinned_host_synced_pages.difference_update(landing)

    def _promote_imported_pages(self, request_id: str, num_pages: int) -> list[int]:
        """Back an import's first `num_pages` host pages with new GPU pages.

        Imports land in the host tier. While the GPU pool has room above the
        read-from-host watermark, the imported pages are restored into device
        pages too, so decode reads them like a locally computed prefix. They are
        host-synced GPU copies of host pages: the residency policy releases them.

        Core promotes a page for every device group at once. With followers the
        leaders go first: a leader page costs one block per leader group (six on
        GLM-5.2) against 25 for the whole page, so the same spare keeps the
        leaders of four times as many pages resident, and the residency policy's
        first release then takes only the followers. Leftover spare completes
        pages from the head, so a shared prefix ends up resident for every class
        where there is room.

        Promotion takes only blocks that hold no cached prefix: a host prefix
        hit also needs its prefix-cached indexer blocks, and a promoted page
        costs one block per device group.
        """
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks[request_id]
        num_pages = min(num_pages, len(host_blocks), self._num_device_pages(request_id))
        state = self._get_request_state(request_id)
        candidates = [
            page_idx
            for page_idx in range(num_pages)
            if not host_blocks[page_idx].is_null and page_idx not in state.in_flight_transfers
        ]
        columns = [manager.get_residency_pages(request_id, candidates) for manager in self.device_managers]
        pages = [
            page_idx for page_idx, blocks in zip(candidates, zip(*columns)) if all(block.is_null for block in blocks)
        ]
        if not pages:
            return []
        budget = min(
            self.gpu_pool.get_num_free_blocks() - self.read_from_host_watermark,
            self.gpu_pool.get_num_uncached_free_blocks(len(pages) * len(self.device_managers)),
        )
        # Pages in the order they were promoted, once: the follower pass sees
        # the leaders' pages again.
        promoted: dict[int, None] = {}
        for residency_class in self._promotion_order():
            managers = self.device_managers_by_class[residency_class]
            cost = len(managers)
            take = pages[: max(budget, 0) // cost]
            if not take:
                break
            blocks = self.gpu_pool.get_new_blocks(len(take) * cost)
            for slot, manager in enumerate(managers):
                revived = manager.revive_device_pages(request_id, take, blocks[slot::cost])
                assert len(revived) == len(take), f"Cannot promote pages of {request_id}"
            budget -= len(take) * cost
            promoted.update(dict.fromkeys(take))
        for class_pages in state.classes.values():
            class_pages.stale_pages.update(page_idx for page_idx in promoted if page_idx < class_pages.synced_pages)
        return list(promoted)

    def _promotion_order(self) -> tuple[HiSparseResidencyClass, ...]:
        """Classes in the order an import spends spare blocks on them."""
        if not self.has_followers:
            return (HISPARSE_LEADER_CLASS,)
        return (HISPARSE_LEADER_CLASS, HISPARSE_FOLLOWER_CLASS)

    def _plan_page_transfers(
        self,
        request_id: str,
        page_indices: Iterable[int],
        budget: int,
        *,
        is_restore: bool = False,
    ) -> None:
        """Core's transfer plan, plus restores of pages promoted for some
        classes only: their other groups carry the null block, which the
        Ascend worker's restore skips. A write-back keeps Core's rule and
        needs every group of the page on device."""
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if host_blocks is None:
            return
        state = self._get_request_state(request_id)
        num_pages = min(len(host_blocks), self._num_device_pages(request_id))
        candidates = (
            page_idx
            for page_idx in page_indices
            if page_idx < num_pages and page_idx not in state.in_flight_transfers and not host_blocks[page_idx].is_null
        )
        deferred_free_host_blocks: list[KVCacheBlock] = []
        deferred_free_blocks: list[KVCacheBlock] = []
        while budget > 0 and (pages := list(itertools.islice(candidates, budget))):
            columns = [manager.get_residency_pages(request_id, pages) for manager in self.device_managers]
            for page_idx, blocks in zip(pages, zip(*columns)):
                if all(block.is_null for block in blocks):
                    continue
                if not is_restore and any(block.is_null for block in blocks):
                    continue
                host_block = host_blocks[page_idx]
                budget -= 1
                deferred_free_host_blocks.append(host_block)
                deferred_free_blocks.extend(block for block in blocks if not block.is_null)
                transfer_id = self.next_transfer_id
                self.next_transfer_id += 1
                plan = HiSparsePageTransfer(
                    transfer_id=transfer_id,
                    host_block_id=host_block.block_id,
                    device_block_ids=tuple(block.block_id for block in blocks),
                    is_restore=is_restore,
                )
                self.pending_transfers[transfer_id] = _PendingTransfer(
                    transfer_id=transfer_id,
                    page=(request_id, page_idx),
                    request_state=state,
                    host_block=host_block,
                    device_blocks=blocks,
                    is_restore=is_restore,
                )
                state.in_flight_transfers[page_idx] = transfer_id
                self.transfers_to_send.append(plan)
        if deferred_free_blocks:
            self.host_manager.block_pool.touch(deferred_free_host_blocks)
            self.gpu_pool.touch(deferred_free_blocks)

    def _apply_enqueued_transfers(self) -> None:
        """Core's lease release once every worker completed the transfer,
        skipping the null blocks of pages promoted for some classes only."""
        freed: list[KVCacheBlock] = []
        for pending in self.pending_transfers.values():
            if (
                pending.enqueue_applied
                or not pending.expected_worker_completions
                or pending.worker_completions < pending.expected_worker_completions
            ):
                continue
            freed.extend(block for block in pending.device_blocks if not block.is_null)
            pending.enqueue_applied = True
        if freed:
            self.gpu_pool.free_blocks(reversed(freed))

    def _class_holds_page(self, residency_class: HiSparseResidencyClass, device_blocks: Sequence[KVCacheBlock]) -> bool:
        """Whether the class's managers hold every block of a transfer's page."""
        return all(
            not device_blocks[self._manager_index[id(manager)]].is_null
            for manager in self.device_managers_by_class[residency_class]
        )

    def all_pages_on_device_by_class(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> dict[HiSparseResidencyClass, bool]:
        """Whether every scheduled request reads only device KV, per class. A
        class whose leader layers are fully on device can take the device-only
        attention path even while followers read from host."""
        self._step_counter += 1
        result = {residency_class: True for residency_class in self._on_device_requests}
        if not self.device_managers:
            return {residency_class: False for residency_class in result}
        for request_id, num_computed_tokens, num_scheduled_tokens in requests:
            for residency_class, managers in self.device_managers_by_class.items():
                if not managers:
                    continue
                first = managers[0]
                num_pages = cdiv(num_computed_tokens + num_scheduled_tokens, first.block_size)
                if len(first.req_to_blocks.get(request_id, ())) < num_pages:
                    result[residency_class] = False
                    continue
                on_device = self._on_device_requests[residency_class]
                epochs = self._on_device_epoch[residency_class]
                if request_id in on_device and epochs.get(request_id) == self._eviction_epoch:
                    continue
                on_device.discard(request_id)
                epochs.pop(request_id, None)
                if any(block.is_null for manager in managers for block in manager.get_residency_row(request_id)):
                    result[residency_class] = False
                    continue
                on_device.add(request_id)
                epochs[request_id] = self._eviction_epoch
        return result

    def all_context_pages_on_device(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> bool:
        """Return whether every scheduled request can read only device KV
        in every class."""
        self.last_pages_on_device_by_class = self.all_pages_on_device_by_class(requests)
        return all(self.last_pages_on_device_by_class.values())

    def take_residency_updates(self, request_ids: Iterable[str]) -> dict[str, HiSparseResidencyUpdate]:
        """Device block ids the worker lacks for the scheduled requests:
        stale pages plus pages appended since the last update, per class.

        Requests that are not scheduled keep their changes until they are:
        only a scheduled request's residency is read.
        """
        updates: dict[str, HiSparseResidencyUpdate] = {}
        if not self.device_managers:
            return updates
        first = self.device_managers[0]
        for request_id in request_ids:
            state = self._get_request_state(request_id)
            num_pages = len(first.req_to_blocks.get(request_id, ()))
            appended = range(min(pages.synced_pages for pages in state.classes.values()), num_pages)
            stale = set().union(*(pages.stale_pages for pages in state.classes.values()))
            if not stale and appended.start >= num_pages:
                continue
            pages = sorted(stale | set(appended))
            block_ids: list[list[int]] = []
            for manager in self.device_managers:
                null_block_id = manager.block_pool.null_block.block_id
                block_ids.append(
                    [
                        null_block_id if (block := manager.get_device_page(request_id, p)) is None else block.block_id
                        for p in pages
                    ]
                )
            updates[request_id] = HiSparseResidencyUpdate(
                pages=pages,
                block_ids=tuple(block_ids),
            )
            for class_pages in state.classes.values():
                class_pages.stale_pages.clear()
                class_pages.synced_pages = num_pages
        return updates

    def has_pending_block_frees(self) -> bool:
        """Whether an in-flight transfer will free GPU or host blocks on completion."""
        return any(
            pending.host_block.ref_cnt == 1
            or (
                pending.page[0] in self.request_states
                and any(
                    self._can_read_from_host(pending.page[0], residency_class)
                    for residency_class in self.hot_managers_by_class
                )
            )
            for pending in self.pending_transfers.values()
        )

    def _complete_transfers(self) -> None:
        completed = [
            pending
            for pending in self.pending_transfers.values()
            if pending.enqueue_applied
            and pending.expected_worker_completions
            and pending.worker_completions >= pending.expected_worker_completions
        ]
        completed_request_ids: dict[str, None] = {}
        host_synced_runs: list[tuple[str, list[int]]] = []
        for pending in completed:
            self.pending_transfers.pop(pending.transfer_id, None)
            request_id, page_idx = pending.page
            pending.request_state.in_flight_transfers.pop(page_idx, None)
            if self.request_states.get(request_id) is pending.request_state:
                if not pending.is_restore:
                    pending.request_state.host_synced_pages.add(page_idx)
                completed_request_ids[request_id] = None
                if page_idx in pending.request_state.host_synced_pages:
                    for residency_class, class_pages in pending.request_state.classes.items():
                        # A page promoted for the leaders only is not on
                        # device for the followers.
                        if self._class_holds_page(residency_class, pending.device_blocks):
                            class_pages.pinned_host_synced_pages.add(page_idx)
                    if host_synced_runs and host_synced_runs[-1][0] == request_id:
                        host_synced_runs[-1][1].append(page_idx)
                    else:
                        host_synced_runs.append((request_id, [page_idx]))
                    if pending.is_restore:
                        self._record_gpu_copy(request_id, page_idx, pending.host_block)
            elif pending.request_state.pending_publication is not None:
                if not pending.is_restore:
                    pending.request_state.host_synced_pages.add(page_idx)
                self._publish_finished_prefix(pending.request_state)
            assert self.host_manager is not None
            self.host_manager.block_pool.free_blocks([pending.host_block])
        for request_id, pages in host_synced_runs:
            state = self.request_states[request_id]
            for residency_class in _RELEASE_ORDER:
                if residency_class == HISPARSE_LEADER_CLASS and self.has_followers:
                    # Released only as the pool needs them.
                    continue
                if self._can_read_from_host(request_id, residency_class):
                    self._release_pages(request_id, state, pages, residency_class)
        for request_id in completed_request_ids:
            state = self.request_states[request_id]
            while state.num_host_synced_prefix_pages in state.host_synced_pages:
                state.num_host_synced_prefix_pages += 1
            self._publish_if_host_synced(request_id)

    def free(self, request_id: str) -> None:
        """Detach the request; its host-synced pages stay readable GPU copies."""
        for requests in self._on_device_requests.values():
            requests.discard(request_id)
        self._pending_import_tokens.pop(request_id, None)
        self._import_pages.pop(request_id, None)
        self._set_import_reservation(request_id, 0)
        state = self.request_states.pop(request_id, None)
        if state is None:
            return
        self._log_eviction(request_id, state)
        publication = state.pending_publication
        if publication is not None and publication.request.is_finished() and state.in_flight_transfers:
            assert self.host_manager is not None
            publication.deferred_free_host_blocks = self.host_manager.req_to_blocks[request_id][: publication.num_pages]
            publication.num_cached_blocks = self.host_manager.num_cached_block.get(request_id, 0)
            # Completed pages need leases too: another allocation may evict
            # them before the remaining copies finish and the prefix publishes.
            self.host_manager.block_pool.touch(publication.deferred_free_host_blocks)
        else:
            # Preemption can cancel a scheduled forward after its write-backs were
            # planned, so its copies do not prove that the KV was computed.
            state.pending_publication = None
        rows = [manager.get_residency_row(request_id) for manager in self.device_managers]
        released: list[KVCacheBlock] = []
        deprioritized: list[KVCacheBlock] = []
        dropped: list[list[int]] = [[] for _ in rows]
        # Tail pages first, each page's blocks across groups adjacent.
        for page_idx in reversed(range(max(map(len, rows), default=0))):
            for manager, row, row_dropped in zip(self.device_managers, rows, dropped):
                if page_idx >= len(row) or row[page_idx].is_null:
                    continue
                block = row[page_idx]
                pages = state.class_pages(self._manager_classes[id(manager)])
                if page_idx in pages.released_pages:
                    self._discard_gpu_copy_reader(block.block_id, (request_id, page_idx, manager))
                elif page_idx in state.host_synced_pages and page_idx not in state.in_flight_transfers:
                    released.append(block)
                else:
                    continue
                deprioritized.append(block)
                row_dropped.append(page_idx)
        if released:
            self.gpu_pool.unpin_blocks(released, self._eviction_watcher)
        if deprioritized:
            self.gpu_pool.deprioritize_blocks(
                block for block in deprioritized if block.block_id not in self._gpu_copy_readers
            )
        for manager, row_dropped in zip(self.device_managers, dropped):
            manager.drop_device_pages(request_id, row_dropped)


def get_ascend_hisparse_coordinator(
    kv_cache_manager: KVCacheManager,
    *,
    num_reprefillable_tokens: int | None = None,
    leader_watermark_ratio: float = 0.5,
    leader_pin: bool = True,
    leader_pin_budget: int = 0,
) -> AscendHiSparseCoordinator:
    """Core's ``get_hisparse_coordinator`` with the per-class policy.

    Built on first call and memoised on the HiSparse managers it binds itself
    to. Must run before the first request is admitted.
    """
    managers = tuple(kv_cache_manager.coordinator.single_type_managers)
    for manager in managers:
        coordinator = getattr(manager, "coordinator", None)
        if coordinator is not None:
            assert isinstance(coordinator, AscendHiSparseCoordinator)
            return coordinator
    coordinator = AscendHiSparseCoordinator(
        kv_cache_manager.kv_cache_config,
        managers,
        kv_cache_manager.max_model_len,
        num_reprefillable_tokens=num_reprefillable_tokens or 0,
        leader_watermark_ratio=leader_watermark_ratio,
        leader_pin=leader_pin,
        leader_pin_budget=leader_pin_budget,
    )
    if coordinator.host_manager is None:
        raise ValueError("No HiSparse cache group is configured.")
    kv_cache_manager.reclaim_blocks = coordinator.try_preallocate_hot
    return coordinator
