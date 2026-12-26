# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
)
from vllm.v1.request import Request

from vllm_ascend.ascend_config import AgentHintConfig
from vllm_ascend.core.agent_hint.params import (
    CacheControlParams,
    ContextManagementEditsParams,
    ContextManagementParams,
    get_agent_hint_params,
)
from vllm_ascend.core.agent_hint.session_event_listener import SessionEventListener

# Agent Hint runtime settings come from the typed additional config.


def compute_ephemeral_range(
    cache_control: CacheControlParams,
) -> EphemeralRange | None:
    if cache_control is None:
        return None
    block_offset = cache_control.block_offset or 0
    return EphemeralRange(
        block_offset=block_offset,
        ttl=cache_control.ttl,
    )


@dataclass
class EphemeralRange:
    """Block range protected by an ephemeral TTL."""

    block_offset: int
    ttl: float


@dataclass
class EditResponse:
    """Result of one context-management edit."""

    session_id: str  # session id
    type: str
    op_status: bool
    expected_op_block_num: int = 0
    actual_op_block_num: int = 0
    fail_reason: str = ""


class SessionAwareManager:
    """Manage HBM block references and TTL state for session-aware caching.

    Hash state is shared with SessionStateManager, which owns reference and offload bookkeeping."""

    def __init__(self, kv_cache_manager: KVCacheManager, config: AgentHintConfig):
        logger.info(
            "SAM: initialized groups=%s block_size=%s hash_block_size=%s",
            kv_cache_manager.num_kv_cache_groups,
            tuple(sprc.block_size for sprc in kv_cache_manager.coordinator.single_type_managers),
            kv_cache_manager.block_pool.hash_block_size,
        )
        self.kv_cache_manager = kv_cache_manager
        self._agent_hint_config = config
        self.num_kv_cache_groups = kv_cache_manager.num_kv_cache_groups
        self.block_size = tuple(sprc.block_size for sprc in self.kv_cache_manager.coordinator.single_type_managers)
        self.hash_block_size = self.kv_cache_manager.block_pool.hash_block_size

        self._session_hashes: dict[str, list[BlockHashState]] = {}
        self._hash_state: dict[BlockHash, BlockHashState] = {}

        self._ttl_manager = TTLManager(on_expired=self._on_ttl_expired, notify_func=self._notify_event)

        self._event_listeners: list[SessionEventListener] = []

        self._session_state_manager = SessionStateManager(
            max_sessions=config.ssm_max_sessions,
            evict_low_ratio=config.ssm_evict_low_ratio,
            session_hash_state=self._session_hashes,
            hash_state=self._hash_state,
            apply_evict_remote_cache_fn=self._on_session_evicted_remote,
            apply_evict_kvblock_fn=self.apply_evict_kvblock,
        )

        self._session_controller = SessionController(
            get_hash_states_for_range=self.get_session_hash_states_for_range,
            get_block_hashes_by_session=self._get_session_block_hash,
            execute_prefetch=self._execute_prefetch,
            apply_offload_kvblock=self.apply_offload_kvblock,
            apply_evict_kvblock=self.apply_evict_kvblock,
            ssm_classify_offload=self._session_state_manager.classify_offload_work,
            ssm_classify_evict=self._session_state_manager.classify_evict_work,
            spm_notify=self._notify_event,
        )

    def on_blocks_allocated_for_request(
        self, request: Request, blocks: KVCacheBlocks, cached_blocks_len_before: tuple[int, ...] | None = None
    ) -> None:
        hint = get_agent_hint_params(request)
        if not hint or hint.session_id is None:
            for group_id, block_ids in enumerate(blocks.get_block_ids()):
                for block_id in block_ids:
                    block = self._get_block(block_id)
                    block.reset_session_state()
            return

        is_prefill = request.num_output_tokens == 0
        per_group_counts = [len(bids) for bids in blocks.get_block_ids()]
        logger.debug(
            "SAM: on_blocks_allocated_for_request request=%s session=%s is_prefill=%s "
            "per_group_blocks=%s cached_before=%s",
            request.request_id,
            hint.session_id,
            is_prefill,
            per_group_counts,
            cached_blocks_len_before,
        )

        self._register_blocks_to_session(
            session_id=hint.session_id,
            blocks=blocks,
            ephemeral_range=compute_ephemeral_range(hint.cache_control),
            cached_blocks_len_before=cached_blocks_len_before,
            is_prefill=is_prefill,
            is_cache_hit=False,
        )

    def on_block_cache_hit_for_request(self, request: Request, blocks: KVCacheBlocks) -> None:
        hint = get_agent_hint_params(request)
        if hint is None or hint.session_id is None:
            return

        logger.debug("SAM: on_block_cache_hit_for_request request=%s session=%s", request.request_id, hint.session_id)

        self._register_blocks_to_session(
            session_id=hint.session_id,
            blocks=blocks,
            ephemeral_range=compute_ephemeral_range(hint.cache_control),
            cached_blocks_len_before=None,
            is_prefill=False,
            is_cache_hit=True,
        )

    def _register_blocks_to_session(
        self,
        session_id: str,
        blocks: KVCacheBlocks,
        ephemeral_range: EphemeralRange | None,
        cached_blocks_len_before: tuple[int, ...] | None,
        is_prefill: bool,
        is_cache_hit: bool,
    ) -> None:
        """Register allocated or cached blocks and synchronize their physical block IDs.

        Allocation resets stale block metadata; cache hits preserve references from other sessions."""
        now = time.monotonic()
        newly_protected_hashes: list[tuple[int, BlockHash]] = []
        newly_protected_ttl: float = 0.0
        protected_block_hashes: list[BlockHash] = []

        for group_id, block_ids in enumerate(blocks.get_block_ids()):
            cached_blocks_len = cached_blocks_len_before[group_id] if cached_blocks_len_before else 0

            for ind, block_id in enumerate(block_ids):
                block = self._get_block(block_id)

                if not is_cache_hit:
                    block.reset_session_state()

                if block.block_hash is None:
                    continue

                physical_hash = get_block_hash(block.block_hash)
                state = self._hash_state.get(physical_hash)

                reactivating_offloaded_ref = state is not None and session_id in state.offloaded_sessions
                if reactivating_offloaded_ref:
                    state.add_ref(session_id)

                if state is not None:
                    state.add_block_id(group_id, block_id)

                if is_cache_hit:
                    is_ephemeral = (
                        ephemeral_range is not None
                        and ephemeral_range.ttl > 0
                        and self.block_size[group_id] // self.hash_block_size * ind <= ephemeral_range.block_offset
                    )
                else:
                    is_ephemeral = (
                        ephemeral_range is not None
                        and ephemeral_range.ttl > 0
                        and self.block_size[group_id] // self.hash_block_size * (cached_blocks_len + ind)
                        <= ephemeral_range.block_offset
                        and is_prefill
                    )
                ttl_expire_at = now + ephemeral_range.ttl if is_ephemeral and ephemeral_range is not None else 0.0

                if not is_cache_hit:
                    block.sessions.add(session_id)
                    block.retained_sessions.add(session_id)
                    self._update_block_meta(
                        block_id,
                        ttl_expire_at=ttl_expire_at,
                    )
                    if is_ephemeral:
                        newly_protected_hashes.append((block_id, block.block_hash))
                        newly_protected_ttl = ttl_expire_at

                else:
                    is_registered = session_id in block.sessions
                    if not is_registered:
                        block.sessions.add(session_id)
                        block.retained_sessions.add(session_id)
                        if is_ephemeral:
                            block.set_session_state(ttl_expire_at=ttl_expire_at)
                        if is_ephemeral:
                            newly_protected_hashes.append((block_id, block.block_hash))
                            newly_protected_ttl = ttl_expire_at

                    elif is_ephemeral:
                        new_expire_at = max(block.ttl_expire_at, ttl_expire_at)
                        block.set_session_state(ttl_expire_at=new_expire_at)
                        newly_protected_hashes.append((block_id, block.block_hash))
                        newly_protected_ttl = new_expire_at

        if ephemeral_range:
            scale_factor = max(self.block_size) // self.hash_block_size
            session_states = self._session_hashes.get(session_id, [])
            block_end = (ephemeral_range.block_offset + scale_factor) // scale_factor * scale_factor
            if ephemeral_range.block_offset + 1 > len(session_states):
                logger.warning("SAM: ephemeral range exceeds session block hashes session=%s", session_id)
                block_end = len(session_states)

            if newly_protected_hashes and session_states:
                protected_block_hashes = [s.block_hash for s in session_states[0:block_end]]

        if protected_block_hashes and newly_protected_ttl > 0.0:
            self._ttl_manager.register(
                block_infos=[],
                session_id=session_id,
                expire_at=newly_protected_ttl,
                protected_block_hashes=protected_block_hashes,
            )
        else:
            logger.debug(
                "SAM: _register_blocks_to_session skip TTL register (protected=%d ttl=%.2f)",
                len(protected_block_hashes),
                newly_protected_ttl,
            )

    def _on_ttl_expired(self, block_id: int, session_id: str) -> None:
        """Clear expired TTL metadata while retaining session references."""

        self._update_block_meta(
            block_id,
            ttl_expire_at=0.0,
        )

    def get_session_hash_states_for_range(
        self,
        session_id: str,
        block_start: int,
        block_end: int,
    ) -> tuple[list[BlockHashState], int, int]:
        """Return hash states for a range expanded to hash-block boundaries."""
        states = self._session_hashes.get(session_id)
        if not states:
            return [], 0, 0

        total = len(states)
        if block_end == -1:
            block_end = total
        block_end = min(block_end, total)

        if block_start >= block_end:
            return [], block_start, block_end

        expanded_start, expanded_end = self._expand_session_block_range(session_id, block_start, block_end)
        sliced = states[expanded_start:expanded_end]

        return sliced, expanded_start, expanded_end

    def _on_session_evicted_remote(self, session_id: str, freed_hashes: list[BlockHash]) -> None:
        """Notify the pooling manager after an eviction."""
        if not freed_hashes:
            return
        logger.debug(
            "SAM: _on_session_evicted_remote session=%s freed_hashes=%d",
            session_id,
            len(freed_hashes),
        )
        self._notify_event("session_evicted", session_id=session_id, block_hashes=freed_hashes)

    def _execute_prefetch(self, session_id: str, block_hashes: list[BlockHash]) -> int:
        """Submit a remote prefetch request."""
        logger.debug(
            "SAM: _execute_prefetch session=%s block_hashes=%d",
            session_id,
            len(block_hashes),
        )
        self._notify_event(
            "context_management_prefetch",
            session_id=session_id,
            block_hashes=block_hashes,
        )
        return len(block_hashes)

    def apply_evict_kvblock(
        self,
        session_id: str,
        work: list[tuple[BlockHashState, list[int | None]]],
        is_session_op: bool,
    ) -> list[BlockHash]:
        """Release session references and TTL entries for evicted HBM blocks.

        Return hashes whose current and offloaded references have both been released."""
        freed_hashes: list[BlockHash] = []
        seen_block_ids: set[int] = set()
        skipped_no_ref = 0

        for state, block_ids in work:
            is_exclusive = not state.has_session_refs
            if is_exclusive:
                freed_hashes.append(state.block_hash)
            for bid in block_ids:
                if bid is None or bid in seen_block_ids:
                    continue
                seen_block_ids.add(bid)
                block = self._get_block(bid)
                if session_id not in block.sessions and session_id not in block.retained_sessions:
                    skipped_no_ref += 1
                    continue
                block.sessions.discard(session_id)
                block.retained_sessions.discard(session_id)
                self._update_block_meta(
                    bid,
                    ttl_expire_at=0.0 if not block.sessions else None,
                )

        if (0, session_id) in self._ttl_manager._entries:
            self._ttl_manager.remove(block_id=0, session_id=session_id)

        if freed_hashes:
            logger.debug(
                "SAM: apply_evict_kvblock [%s] is_session_op=%s states=%d freed_hashes=%d blocks=%d skipped_no_ref=%d",
                session_id,
                is_session_op,
                len(work),
                len(freed_hashes),
                len(seen_block_ids),
                skipped_no_ref,
            )
        return freed_hashes

    def _get_session_global_block_ids(
        self,
        session_id: str,
        block_start: int,
        block_end: int,
    ) -> tuple[tuple[list[int], ...], list[BlockHash]]:
        """Map a session hash range to per-group physical block IDs."""
        result: tuple[list[int], ...] = tuple([] for _ in range(self.num_kv_cache_groups))

        states = self._session_hashes.get(session_id)
        if not states:
            logger.warning("SAM: no block hashes found session=%s", session_id)
            return result, []

        total = len(states)
        if block_end == -1:
            block_end = total
        block_end = min(block_end, total)

        if block_start < 0 or block_end < 0 or block_start >= block_end:
            logger.warning(
                "SAM: invalid block range session=%s range=[%s,%s)",
                session_id,
                block_start,
                block_end,
            )
            return result, []

        expanded_start, expanded_end = self._expand_session_block_range(session_id, block_start, block_end)
        union_states = states[expanded_start:expanded_end]
        union_hashes = [s.block_hash for s in union_states]

        for state in union_states:
            for gid, bid in enumerate(state.block_ids_per_group):
                if bid is not None and bid not in result[gid]:
                    result[gid].append(bid)

        return result, union_hashes

    def _get_session_block_hash(self, session_id: str, block_start: int, block_end: int) -> list[BlockHash]:
        """Return the session block hashes in the requested range."""
        states = self._session_hashes.get(session_id)
        if not states:
            return []
        if block_end == -1:
            block_end = len(states)
        result = [s.block_hash for s in states[block_start:block_end]]

        return result

    def add_event_listener(self, listener: SessionEventListener):
        """Register a session event listener."""

        self._event_listeners.append(listener)

    def process_prefetch_req(self, num_unfinished_requests: int) -> None:
        """Process queued prefetch work and restore completed prefetches."""
        for listener in tuple(self._event_listeners):
            handler = getattr(listener, "process_prefetch_req", None)
            if handler is not None:
                results = handler(num_unfinished_requests)
                for session_id, block_hashes in results:
                    self._session_state_manager.process_prefetch_hashes(session_id, block_hashes)
                    self._restore_prefetched_blocks(session_id, block_hashes)
                break

    def _restore_prefetched_blocks(
        self,
        session_id: str,
        block_hashes: list[BlockHash],
    ) -> None:
        """Restore session references after a remote prefetch completes."""
        seen_block_ids: set[int] = set()
        for block_hash in block_hashes:
            state = self._hash_state.get(block_hash)
            if state is None or session_id not in state.ref_sessions:
                continue
            for bid in state.block_ids_per_group:
                if bid is None or bid in seen_block_ids:
                    continue
                seen_block_ids.add(bid)
                block = self._get_block(bid)
                if session_id in block.retained_sessions and session_id not in block.sessions:
                    block.sessions.add(session_id)
                    self._update_block_meta(bid)

    def _notify_event(self, event_type: str, **kwargs):
        """Notify listeners while isolating listener failures."""
        ret = 0
        handler_count = 0
        for listener in tuple(self._event_listeners):
            handler = getattr(listener, f"on_{event_type}", None)
            if handler is None:
                continue
            handler_count += 1

            try:
                ret = handler(**kwargs)
            except Exception:
                logger.exception(
                    "SAM: listener=%r failed event=%s kwargs=%s",
                    listener,
                    event_type,
                    list(kwargs.keys()),
                )

        return ret

    def on_request_completed(self, request_id: str, session_id: str | None) -> None:
        """Mark the session inactive and run edits deferred to request completion."""

        self._session_controller.on_request_completed(request_id)
        if session_id:
            self._session_state_manager.mark_session_inactive(session_id)

    def tick(self, now: float | None = None) -> None:
        """Expire due TTL entries."""
        self._ttl_manager.tick(now)
        self._session_state_manager._try_evict_if_needed()

    def register_agent_hint(
        self,
        request_id: str,
        session_id: str | None,
        context_management: ContextManagementParams | None,
    ) -> list[Any] | None:
        """register context management to session controller"""
        return self._session_controller.process_request_edits(request_id, session_id, context_management)

    def register_session_block_hash(self, session_id: str, block_hashes: list[BlockHash]) -> None:
        """Register newly available block hashes for the request session."""
        prev_states = self._session_hashes.get(session_id, [])
        prev_count = len(prev_states)
        new_count = len(block_hashes)

        if new_count == prev_count and prev_count > 0:
            if prev_states[0].block_hash == block_hashes[0] and prev_states[-1].block_hash == block_hashes[-1]:
                self._session_state_manager._lru.touch(session_id)
                return

        if new_count > prev_count and prev_count > 0:
            if prev_states[-1].block_hash == block_hashes[prev_count - 1]:
                tail = block_hashes[prev_count:]

                self._session_state_manager.append_session_block_hashes(session_id, tail)
                return

        self._session_state_manager.set_session_block_hashes(session_id, block_hashes)

    def _get_block(self, block_id: int) -> KVCacheBlock:
        return self.kv_cache_manager.block_pool.blocks[block_id]

    def _update_block_meta(
        self,
        block_id: int,
        ttl_expire_at: float | None = None,
    ) -> None:
        """Apply TTL changes and re-evaluate block session metadata."""
        block_pool = self.kv_cache_manager.block_pool
        block = block_pool.blocks[block_id]
        if ttl_expire_at is not None:
            block.set_session_state(ttl_expire_at=ttl_expire_at)
        if block.ref_cnt == 0 and not block.is_null:
            block_pool.free_block_queue.on_block_meta_changed(block)

    def _expand_session_block_range(
        self,
        session_id: str,
        block_start: int,
        block_end: int,
    ) -> tuple[int, int]:
        """Expand a session block range to hash-block boundaries."""
        assert block_start >= 0
        assert block_end >= block_start

        if block_start == block_end:
            return block_start, block_end

        states = self._session_hashes.get(session_id)
        if not states:
            logger.warning("SAM: cannot expand range; no block hashes session=%s", session_id)
            return 0, 0

        base_block_count = len(states)

        expanded_start = block_start
        expanded_end = block_end

        for group_block_size in self.block_size:
            assert group_block_size % self.hash_block_size == 0

            scale_factor = group_block_size // self.hash_block_size

            group_block_start = (block_start // scale_factor) * scale_factor

            group_block_end = (block_end + scale_factor - 1) // scale_factor * scale_factor

            expanded_start = min(expanded_start, group_block_start)
            expanded_end = max(expanded_end, group_block_end)

        expanded_end = min(expanded_end, base_block_count)

        return expanded_start, expanded_end

    def apply_offload_kvblock(
        self,
        session_id: str,
        hbm_work: list[tuple[BlockHashState, list[int | None]]],
    ) -> None:
        """Release current HBM references for first-time offloaded blocks.

        Optionally protect the physical bindings with a TTL for later eviction."""
        if not hbm_work:
            return
        seen_block_ids: set[int] = set()
        for _, block_ids in hbm_work:
            for bid in block_ids:
                if bid is None or bid in seen_block_ids:
                    continue
                seen_block_ids.add(bid)
                block = self._get_block(bid)
                if session_id not in block.sessions:
                    continue
                block.sessions.discard(session_id)
                self._update_block_meta(
                    bid,
                    ttl_expire_at=0.0 if not block.sessions else None,
                )
        if self._agent_hint_config.offload_ttl_protect:
            self._ttl_manager.register(
                block_infos=[],
                session_id=session_id,
                expire_at=time.monotonic() + 3600,
                protected_block_hashes=[state.block_hash for state, _ in hbm_work],
            )
        logger.debug(
            "SAM: apply_offload_kvblock [%s] first-offload states=%d (ttl_protect=%s)",
            session_id,
            len(hbm_work),
            self._agent_hint_config.offload_ttl_protect,
        )


@dataclass
class TTLBlockEntry:
    block_id: int
    session_id: str
    ttl_expire_at: float
    block_hashes: list[BlockHash]
    update_SPM_only: bool = False


class TTLTimerWheel:
    """Best-effort timer wheel for TTL-protected free KV cache blocks.

    This class does not mutate the free-block queue. It only tracks when a
    block may become eligible for promotion out of zone C. Callers should
    validate that returned blocks are still in the free queue, then call
    FreeKVCacheBlockQueue.promote_to_zone_a/b() as appropriate.
    """

    def __init__(self, tick_count: int = 60):
        """Initialize the timer wheel.

        Parameters
        ----------
        tick_count : int
            Number of slots in the wheel. Each slot corresponds to one
            time unit (second). A block whose TTL expires at time T is
            placed in slot ``int(T) % tick_count``. The wheel wraps
            around, so tick_count also determines the maximum TTL
            range that can be uniquely tracked.
        """
        self.slots: list[list[TTLBlockEntry]] = [[] for _ in range(tick_count)]
        self.current_slot = 0
        self.tick_count = tick_count

        logger.info("TTLTimerWheel: initialized slots=%s", tick_count)

    def insert(self, block: TTLBlockEntry, expire_at: float) -> None:
        """Insert a block into the wheel at the slot corresponding to
        its expiration time.

        Parameters
        ----------
        block : TTLBlockEntry
            The block entry to track.
        expire_at : float
            Absolute timestamp (e.g. time.monotonic()) at which the
            block's TTL expires. The block is placed in slot
            ``int(expire_at) % tick_count``.
        """
        tick_index = int(expire_at) % self.tick_count
        self.slots[tick_index].append(block)

    def remove(self, block: TTLBlockEntry) -> None:
        """Remove a block from the wheel.

        Uses the block's ``ttl_expire_at`` to locate its slot.
        If the block has already been collected by ``advance()``
        (i.e. its TTL already expired), it won't be found in the
        wheel and a warning is logged instead of raising an error.

        Parameters
        ----------
        block : TTLBlockEntry
            The block entry to remove. Must be the same object that
            was passed to ``insert()`` (uses list.remove identity
            check).
        """
        tick_index = int(block.ttl_expire_at) % self.tick_count
        slot = self.slots[tick_index]
        try:
            slot.remove(block)
        except ValueError:
            logger.warning(
                "TTLTimerWheel: block=%d slot=%d expire_at=%.2f already removed",
                block.block_id,
                tick_index,
                block.ttl_expire_at,
            )
            return

    def advance(self, now: float) -> list[TTLBlockEntry]:
        """Advance the wheel to the current time and return all blocks
        whose TTL has expired.

        Moves ``current_slot`` forward to ``int(now) % tick_count``,
        collecting and clearing every slot along the way. The returned
        blocks are those whose TTL deadline falls in the time range
        between the previous position and the current time.

        Important: this method only **identifies** expired blocks; it
        does not mutate the free-block queue or change block zones.
        Callers should validate that returned blocks are still in the
        free queue, then apply the appropriate zone transition.

        Parameters
        ----------
        now : float
            Current time, typically ``time.monotonic()``.

        Returns
        -------
        list[TTLBlockEntry]
            All blocks that expired between the previous wheel
            position and ``now``.
        """
        expired = []
        target_slot = int(now) % self.tick_count
        while self.current_slot != target_slot:
            expired.extend(self.slots[self.current_slot])
            self.slots[self.current_slot].clear()
            self.current_slot = (self.current_slot + 1) % self.tick_count
        if len(expired) > 0:
            logger.debug(
                "Advancing TTLTimerWheel to time %.2f, (current_slot=%s). Expired blocks: %s.",
                now,
                self.current_slot,
                [block.block_id for block in expired],
            )

        return expired


class TTLManager:
    """Track session and ephemeral block TTL expirations."""

    def __init__(
        self,
        on_expired: Callable[[int, str], None],
        notify_func: Callable[..., None],
    ):
        """Initialize the TTL timer wheel."""
        self._on_expired = on_expired
        self._spm_notify_func = notify_func
        self._entries: dict[tuple[int, str], TTLBlockEntry] = {}
        self._timer_wheel = TTLTimerWheel(tick_count=3600)

        logger.info("TTLManager: initialized on_expired=%s", getattr(on_expired, "__name__", repr(on_expired)))

    def register(
        self,
        block_infos: list[tuple[int, list[BlockHash]]],
        session_id: str,
        expire_at: float,
        protected_block_hashes: list[BlockHash] | None = None,
    ) -> None:
        """Register or refresh TTL entries for protected blocks."""
        protected_hash_len = 0
        if protected_block_hashes is not None and len(protected_block_hashes) > 0:
            block_infos.append((0, protected_block_hashes))
            protected_hash_len = len(protected_block_hashes)
        else:
            return

        for block_info in block_infos:
            key = (block_info[0], session_id)
            if key in self._entries:
                old_entry = self._entries[key]
                if expire_at > old_entry.ttl_expire_at:
                    self._timer_wheel.remove(old_entry)
                    old_entry.ttl_expire_at = expire_at
                    old_entry.block_hashes = block_info[1]
                    self._timer_wheel.insert(old_entry, expire_at)

            else:
                entry = TTLBlockEntry(
                    block_id=block_info[0], session_id=session_id, ttl_expire_at=expire_at, block_hashes=block_info[1]
                )
                self._entries[key] = entry
                self._timer_wheel.insert(entry, expire_at)
        logger.debug(
            "TTLManager: register session=%s expire_at=%s protected_hashes=%s",
            session_id,
            expire_at,
            protected_hash_len,
        )

        protected_key = (0, session_id)
        if protected_key in self._entries:
            entry = self._entries[protected_key]
            self._spm_notify_func("session_blocks_protected", session_id=session_id, block_hashes=entry.block_hashes)

    def remove(self, block_id: int, session_id: str) -> None:
        """Remove TTL entries for the specified blocks."""
        key = (block_id, session_id)
        if key in self._entries:
            entry = self._entries.pop(key)
            self._timer_wheel.remove(entry)
            if block_id == 0:
                remove_hashes = set()
                remove_hashes.update(entry.block_hashes)
                self._spm_notify_func("session_ttl_expired", session_id=session_id, block_hashes=list(remove_hashes))
        else:
            logger.warning("TTLManager: entry not found block=%s session=%s", block_id, session_id)

    def tick(self, now: float | None = None) -> None:
        """Return entries whose TTL has expired."""
        now = now if now is not None else time.monotonic()
        expired_entries = self._timer_wheel.advance(now)
        for entry in expired_entries:
            if now >= entry.ttl_expire_at:
                self._entries.pop((entry.block_id, entry.session_id), None)
                if entry.block_id == 0:
                    self._spm_notify_func(
                        "session_ttl_expired", session_id=entry.session_id, block_hashes=entry.block_hashes
                    )
                else:
                    self._on_expired(entry.block_id, entry.session_id)


class SessionController:
    """Execute and defer context-management edits."""

    def __init__(
        self,
        *,
        get_hash_states_for_range: Callable[..., tuple[list[BlockHashState], int, int]],
        get_block_hashes_by_session: Callable[[str, int, int], list[BlockHash]],
        execute_prefetch: Callable[..., int],
        apply_offload_kvblock: Callable[..., None],
        apply_evict_kvblock: Callable[..., list[BlockHash]],
        ssm_classify_offload: Callable[..., dict],
        ssm_classify_evict: Callable[..., dict],
        spm_notify: Callable[..., None],
    ):
        self._get_hash_states_for_range = get_hash_states_for_range
        self._get_block_hashes_by_session = get_block_hashes_by_session
        self._execute_prefetch = execute_prefetch
        self._apply_offload_kvblock = apply_offload_kvblock
        self._apply_evict_kvblock = apply_evict_kvblock
        self._ssm_classify_offload = ssm_classify_offload
        self._ssm_classify_evict = ssm_classify_evict
        self._spm_notify = spm_notify

        # request_id -> [(edit, session_id), ...]
        self._pending_edits: dict[str, list[tuple[ContextManagementEditsParams, str]]] = {}

        logger.info("SessionController: initialized")

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def process_request_edits(
        self,
        request_id: str,
        session_id: str | None,
        context_management: ContextManagementParams | None,
    ) -> list[EditResponse] | None:
        """Execute management-request edits and defer edits attached to inference requests."""
        if context_management is None or context_management.edits is None:
            return

        if session_id is None:
            logger.warning("SessionController: edits require session_id request=%s", request_id)
            return

        if context_management.manage_request:
            logger.debug(
                "SessionController: processing edits request=%s session=%s count=%d",
                request_id,
                session_id,
                len(context_management.edits),
            )
            edit_results = []
            for edit in context_management.edits:
                edit_results.append(self._execute_single_edit(edit, session_id))
                if edit_results[-1].op_status:
                    logger.debug(
                        "SessionController: edit session=%s type=%s status=%s range=[%s,%s) actual_blocks=%s",
                        session_id,
                        edit.type,
                        edit_results[-1].op_status,
                        edit.block_start,
                        edit.block_end,
                        edit_results[-1].actual_op_block_num,
                    )
                else:
                    logger.debug(
                        "SessionController: edit session=%s type=%s status=%s range=[%s,%s) reason=%s",
                        session_id,
                        edit.type,
                        edit_results[-1].op_status,
                        edit.block_start,
                        edit.block_end,
                        edit_results[-1].fail_reason,
                    )
            return edit_results
        else:
            logger.debug(
                "SessionController: defer edits=%d request=%s session=%s",
                len(context_management.edits),
                request_id,
                session_id,
            )
            self._pending_edits[request_id] = [
                (edit, session_id) for edit in context_management.edits if edit.type != "prefetch"
            ]

    def on_request_completed(self, request_id: str) -> None:
        """Execute edits deferred until request completion."""
        pending = self._pending_edits.pop(request_id, None)
        if pending is None:
            return

        logger.debug("SessionController: execute deferred edits=%d request=%s", len(pending), request_id)
        for edit, session_id in pending:
            result = self._execute_single_edit(edit, session_id)
            if result.op_status:
                logger.debug(
                    "SessionController: edit session=%s type=%s status=%s range=[%s,%s) actual_blocks=%s",
                    session_id,
                    edit.type,
                    result.op_status,
                    edit.block_start,
                    edit.block_end,
                    result.actual_op_block_num,
                )
            else:
                logger.debug(
                    "SessionController: edit session=%s type=%s status=%s range=[%s,%s) reason=%s",
                    session_id,
                    edit.type,
                    result.op_status,
                    edit.block_start,
                    edit.block_end,
                    result.fail_reason,
                )

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------
    def _execute_single_edit(
        self,
        edit: ContextManagementEditsParams,
        session_id: str,
    ) -> EditResponse:
        """Validate, execute, and report a single edit."""
        if edit.target != "session" and (edit.block_start is None or edit.block_end is None):
            logger.debug("SessionController: edit type=%s has no block range edit=%s", edit.type, edit)
            return EditResponse(
                session_id=session_id,
                type=edit.type,
                op_status=False,
                fail_reason=f"invalid block start {edit.block_start} or block end {edit.block_end}",
            )

        logger.debug(
            "SessionController: execute type=%s session=%s range=[%s,%s)",
            edit.type,
            session_id,
            edit.block_start,
            edit.block_end,
        )

        if edit.type not in ("offload", "prefetch", "evict"):
            logger.warning("SessionController: unsupported edit type=%s", edit.type)
            return EditResponse(
                session_id=session_id, type=edit.type, op_status=False, fail_reason=f"invalid edit type {edit.type}"
            )

        actual_process_blocks = 0
        op_result = True
        fail_reason = ""
        is_session_op = edit.target == "session"

        total_block_length = len(self._get_block_hashes_by_session(session_id, 0, -1))
        op_result, fail_reason = self.process_edit_index(edit, total_block_length, session_id)

        if op_result:
            if edit.type == "prefetch":
                block_hashes_for_spm = self._get_block_hashes_by_session(session_id, edit.block_start, edit.block_end)
                actual_process_blocks = self._execute_prefetch(session_id, block_hashes_for_spm)
            else:
                states, expanded_start, expanded_end = self._get_hash_states_for_range(
                    session_id, edit.block_start, edit.block_end
                )

                if edit.type == "offload":
                    work = self._ssm_classify_offload(session_id, states)
                    self._apply_offload_kvblock(session_id, work["hbm_work"])
                    if work["remote_work"]:
                        self._spm_notify("context_management_offload", block_hashes=work["remote_work"])
                    actual_process_blocks = len(states) - len(work["skipped"])
                else:
                    work = self._ssm_classify_evict(session_id, states, is_session_op, expanded_start, expanded_end)
                    freed_hashes = self._apply_evict_kvblock(
                        session_id,
                        work["hbm_only_work"] + work["hbm_and_remote_work"],
                        is_session_op,
                    )
                    if freed_hashes:
                        self._spm_notify(
                            "session_evicted",
                            session_id=session_id,
                            block_hashes=freed_hashes,
                        )
                    # freed_hashes
                    actual_process_blocks = len(states)

        return EditResponse(
            session_id=session_id,
            type=edit.type,
            op_status=op_result,
            expected_op_block_num=edit.block_end - edit.block_start,
            actual_op_block_num=actual_process_blocks,
            fail_reason=fail_reason,
        )

    def process_edit_index(
        self, edit: ContextManagementEditsParams, candidate_list_length: int, session_id: str
    ) -> tuple[bool, str]:
        if edit.block_start is None:
            edit.block_start = 0

        if edit.block_end is None:
            edit.block_end = candidate_list_length
        else:
            edit.block_end += 1

        if candidate_list_length == 0:
            edit.block_start = edit.block_end = 0
            fail_reason = (
                f"session_id {session_id} has {candidate_list_length} hash/block in SAM, "
                f"fail to perform edit {edit.type}"
            )
            logger.warning(
                "SessionController: session=%s has no block references; cannot apply edit",
                session_id,
            )
            return (False, fail_reason)

        if edit.block_end < edit.block_start:
            fail_reason = f"block start {edit.block_start} is larger or equal to block end {edit.block_end}"
            edit.block_start = edit.block_end = 0
            return (False, fail_reason)

        if edit.block_start > candidate_list_length:
            logger.warning(
                "Edit range [%s,%s) exceeds session block count %s; cannot perform %s",
                edit.block_end,
                edit.block_start,
                candidate_list_length,
                edit.type,
            )
            fail_reason = (
                f"block start {edit.block_start} or block end {edit.block_end} out of range {candidate_list_length}"
            )
            edit.block_start = edit.block_end = 0
            return (False, fail_reason)

        return (True, "")


@dataclass
class BlockHashState:
    """Track session references, offload state, and physical block IDs for one block hash."""

    block_hash: BlockHash
    ref_sessions: set[str] = field(default_factory=set)
    offloaded_sessions: dict[str, int] = field(default_factory=dict)
    max_offload_count: int = 2
    # index = group_id, value = physical block_id (None = not materialized)
    block_ids_per_group: list[int | None] = field(default_factory=list)

    @property
    def offload_count(self) -> int:
        """Return the hash-wide offload level.

        A hash remains at level 0 while any session still holds a current HBM
        reference. Only after all sessions have been offloaded can its level be
        derived from the per-session retained levels.
        """
        if self.ref_sessions:
            return 0
        return min(self.offloaded_sessions.values(), default=0)

    def add_ref(self, session_id: str) -> bool:
        """Add/reactivate one HBM ref without changing other sessions' levels."""
        if session_id in self.ref_sessions:
            return False
        self.ref_sessions.add(session_id)
        return self.offloaded_sessions.pop(session_id, None) is not None

    def remove_ref(self, session_id: str) -> bool:
        """Consume one current or offloaded claim; return True when none remain."""
        if session_id in self.ref_sessions:
            self.ref_sessions.discard(session_id)
        else:
            self.offloaded_sessions.pop(session_id, None)
        return not self.has_session_refs

    def has_ref_for_session(self, session_id: str) -> bool:
        """Return whether the specified session holds a current or retained ref."""
        return session_id in self.ref_sessions or session_id in self.offloaded_sessions

    @property
    def has_session_refs(self) -> bool:
        """Return whether any session still holds a ref to this hash."""
        return bool(self.ref_sessions or self.offloaded_sessions)

    def offload_once(self, session_id: str) -> bool:
        """Offload one existing ref and advance only this session's level.

        Returns whether the hash-wide minimum level transitions into
        ``max_offload_count`` and SPM must be notified. A session that never
        held either a current or retained ref is not allowed to create one.
        """
        if not self.has_ref_for_session(session_id):
            return False

        previous_count = self.offload_count
        session_count = self.offloaded_sessions.get(session_id, 0)
        if session_count >= self.max_offload_count:
            return False

        self.ref_sessions.discard(session_id)
        self.offloaded_sessions[session_id] = min(session_count + 1, self.max_offload_count)
        return previous_count < self.max_offload_count and self.offload_count == self.max_offload_count

    def add_block_id(self, group_id: int, block_id: int) -> None:
        """Bind a physical block ID for one KV cache group."""
        if group_id >= len(self.block_ids_per_group):
            self.block_ids_per_group.extend([None] * (group_id + 1 - len(self.block_ids_per_group)))
        self.block_ids_per_group[group_id] = block_id

    def remove_block_id(self, block_id: int) -> bool:
        """Unregister a physical block (by value, across all groups).

        Returns True if the block was present and cleared; False if it
        was not found (no-op -- happens on duplicate free or when the hash
        was never materialized in any block).
        """
        found = False
        for gid, bid in enumerate(self.block_ids_per_group):
            if bid == block_id:
                self.block_ids_per_group[gid] = None
                found = True
        return found

    def snapshot_block_ids(self) -> list[int | None]:
        """Return a snapshot of physical block IDs."""
        return list(self.block_ids_per_group)

    def clear_block_ids(self) -> None:
        """Clear all physical block bindings, keeping per-group shape."""
        self.block_ids_per_group = [None] * len(self.block_ids_per_group)


class SessionLRU:
    """Session LRU container -- pure data structure, unaware of hash-level state.

    Maintains two indexes:
      - ``_lru``: OrderedDict[sid -> last_touch_ts], iteration order is the LRU
        order (older entries first)
      - ``_session_hash_count``: sid -> hash count, used as the evict-candidate
        ordering key (fewer hashes evicted first)

    Candidate selection rule: exclude active sessions -> sort by hash_count
    ascending -> ties keep LRU order.
    """

    def __init__(self, max_sessions: int = 1000):
        self._lru: OrderedDict[str, float] = OrderedDict()
        self._session_hash_count: dict[str, int] = {}
        self.max_sessions = max_sessions

    def touch(self, session_id: str) -> None:
        """Move session to the end (most recently used)."""
        if session_id in self._lru:
            self._lru.move_to_end(session_id)
        else:
            self._lru[session_id] = time.monotonic()

    def remove(self, session_id: str) -> None:
        """Drop session from both LRU and hash-count index."""
        self._lru.pop(session_id, None)
        self._session_hash_count.pop(session_id, None)

    def set_hash_count(self, session_id: str, count: int) -> None:
        """Update hash count used as evict ordering key."""
        self._session_hash_count[session_id] = count

    def hash_count(self, session_id: str) -> int:
        """Current hash count for a session (0 when unknown)."""
        return self._session_hash_count.get(session_id, 0)

    def is_managed(self, session_id: str) -> bool:
        return session_id in self._lru

    def is_full(self) -> bool:
        return len(self._lru) >= self.max_sessions

    def get_evict_candidates(
        self,
        count: int = 1,
        active_session_ids: set[str] | None = None,
    ) -> list[str]:
        """Return up to ``count`` inactive sessions, least-hash-count first.

        Ties on hash_count preserve LRU order (stable sort keeps older
        entries first).
        """
        active = active_session_ids or set()
        candidates = [sid for sid in self._lru if sid not in active]
        candidates.sort(key=lambda sid: self._session_hash_count.get(sid, 0))
        return candidates[:count]

    def __len__(self) -> int:
        return len(self._lru)

    def __contains__(self, session_id: str) -> bool:
        return session_id in self._lru


class SessionStateManager:
    """Own session hash state, reference counts, offload levels, and LRU eviction.

    HBM changes are delegated to SessionAwareManager."""

    def __init__(
        self,
        max_sessions: int = 1000,
        evict_low_ratio: float = 0.8,
        session_hash_state: dict[str, list[BlockHashState]] | None = None,
        hash_state: dict[BlockHash, BlockHashState] | None = None,
        apply_evict_remote_cache_fn: Callable[[str, list[BlockHash]], int | None] | None = None,
        apply_evict_kvblock_fn: Callable[[str, list[tuple[BlockHashState, list[int | None]]], bool], list[BlockHash]]
        | None = None,
    ):
        logger.info(
            "SSM: initialized max_sessions=%d evict_low_ratio=%s "
            "shared_session_hash_state=%s shared_hash_state=%s "
            "has_evict_remote_cb=%s has_evict_kvblock_cb=%s",
            max_sessions,
            evict_low_ratio,
            session_hash_state is not None,
            hash_state is not None,
            apply_evict_remote_cache_fn is not None,
            apply_evict_kvblock_fn is not None,
        )
        self._session_hash_state: dict[str, list[BlockHashState]] = (
            session_hash_state if session_hash_state is not None else {}
        )
        self._hash_state: dict[BlockHash, BlockHashState] = hash_state if hash_state is not None else {}
        self._lru = SessionLRU(max_sessions=max_sessions)
        self._active_session_ids: set[str] = set()
        self._evict_low_watermark = int(max_sessions * min(max(evict_low_ratio, 0.0), 1.0))

        self._apply_evict_remote_cache_fn = apply_evict_remote_cache_fn
        self._apply_evict_kvblock_fn = apply_evict_kvblock_fn

        # Active session tracking

    def mark_session_active(self, session_id: str) -> None:
        if session_id not in self._active_session_ids:
            self._active_session_ids.add(session_id)

    def mark_session_inactive(self, session_id: str) -> None:
        if session_id in self._active_session_ids:
            self._active_session_ids.discard(session_id)

    def set_session_block_hashes(
        self,
        session_id: str,
        new_hashes: list[BlockHash],
    ) -> None:
        """Reconcile a session's ordered hashes with global hash state."""
        old_states = self._session_hash_state.get(session_id, [])
        old_hashes = {s.block_hash for s in old_states}
        new_set = set(new_hashes)

        if old_states and old_hashes == new_set:
            self._lru.touch(session_id)
            return

        removed = [s for s in old_states if s.block_hash not in new_set]
        added = [h for h in new_hashes if h not in old_hashes]
        if removed or added:
            logger.debug(
                "SSM: set hashes session=%s old=%d new=%d added=%d removed=%d",
                session_id,
                len(old_states),
                len(new_hashes),
                len(added),
                len(removed),
            )

        for state in removed:
            if state.remove_ref(session_id):
                del self._hash_state[state.block_hash]

        new_count = 0
        reset_count = 0
        new_state_list: list[BlockHashState] = []
        for h in new_hashes:
            state = self._hash_state.get(h)
            if h in old_hashes:
                assert state is not None
            elif state is not None:
                if state.add_ref(session_id):
                    reset_count += 1
            else:
                state = BlockHashState(
                    block_hash=h,
                    ref_sessions={session_id},
                )
                self._hash_state[h] = state
                new_count += 1
            new_state_list.append(state)

        self._session_hash_state[session_id] = new_state_list

        if new_count or reset_count:
            logger.debug(
                "SSM: set hashes session=%s new_global=%d reset_hbm=%d total=%d",
                session_id,
                new_count,
                reset_count,
                len(self._hash_state),
            )
        self._lru.set_hash_count(session_id, len(new_hashes))
        self.mark_session_active(session_id)
        self._lru.touch(session_id)

    def append_session_block_hashes(
        self,
        session_id: str,
        tail_hashes: list[BlockHash],
    ) -> None:
        """Append-only fast path: register only the tail hashes that were
        added since the last registration.

        Caller (SAM.register_session_block_hash) guarantees:
          - tail_hashes is the suffix beyond the previously registered count
          - the previously registered prefix is unchanged

        Complexity: O(len(tail_hashes)) instead of O(n) full diff.
        """
        state_list = self._session_hash_state.get(session_id)

        new_count = 0
        reset_count = 0
        for h in tail_hashes:
            state = self._hash_state.get(h)
            if state is not None:
                if state.add_ref(session_id):
                    reset_count += 1
            else:
                state = BlockHashState(
                    block_hash=h,
                    ref_sessions={session_id},
                )
                self._hash_state[h] = state
                new_count += 1
            state_list.append(state)

        if new_count or reset_count:
            logger.debug(
                "SSM: append hashes session=%s tail=%d new_global=%d reset_hbm=%d total=%d",
                session_id,
                len(tail_hashes),
                new_count,
                reset_count,
                len(state_list),
            )
        self._lru.set_hash_count(session_id, len(state_list))
        self.mark_session_active(session_id)
        self._lru.touch(session_id)

    def classify_offload_work(
        self,
        session_id: str,
        states: list[BlockHashState],
    ) -> dict[str, list]:
        """Classify offload work and advance per-session offload levels.

        Physical block bindings are retained for subsequent eviction."""
        hbm_work: list[tuple[BlockHashState, list[int | None]]] = []
        remote_work: list[BlockHash] = []
        skipped: list[BlockHashState] = []
        skip_reasons: dict[str, int] = {}
        for state in states:
            if not state.has_ref_for_session(session_id):
                skipped.append(state)
                skip_reasons["no_ref"] = skip_reasons.get("no_ref", 0) + 1
                continue

            session_count = state.offloaded_sessions.get(session_id, 0)
            if session_count >= state.max_offload_count:
                skipped.append(state)
                skip_reasons["max_reached"] = skip_reasons.get("max_reached", 0) + 1
                continue

            was_current = session_id in state.ref_sessions
            reached_bottom = state.offload_once(session_id)
            block_ids_snapshot = state.snapshot_block_ids()
            if was_current:
                hbm_work.append((state, block_ids_snapshot))
            if reached_bottom:
                remote_work.append(state.block_hash)

        logger.debug(
            "SSM: offload work session=%s hbm=%d remote=%d skipped=%d",
            session_id,
            len(hbm_work),
            len(remote_work),
            len(skipped),
        )
        self._lru.touch(session_id)
        return {"hbm_work": hbm_work, "remote_work": remote_work, "skipped": skipped}

    def classify_evict_work(
        self,
        session_id: str,
        states: list[BlockHashState],
        is_session_op: bool | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> dict[str, list]:
        """Classify eviction work and release the session's hash references.

        Physical block changes are delegated to SessionAwareManager. Session
        hash entries are trimmed using the expanded range when provided.
        """
        hbm_only_work: list[tuple[BlockHashState, list[int | None]]] = []
        hbm_and_remote_work: list[tuple[BlockHashState, list[int | None]]] = []
        for state in states:
            fully_released = state.remove_ref(session_id)
            block_ids_snapshot = state.snapshot_block_ids()
            if fully_released:
                state.clear_block_ids()
                self._hash_state.pop(state.block_hash, None)
                hbm_and_remote_work.append((state, block_ids_snapshot))
            else:
                hbm_only_work.append((state, block_ids_snapshot))

        if is_session_op is None:
            session_states = self._session_hash_state.get(session_id, [])
            is_session_op = len(states) >= len(session_states)
        if is_session_op:
            self._session_hash_state.pop(session_id, None)
            self._lru.remove(session_id)
        elif start is not None and end is not None:
            old = self._session_hash_state.get(session_id)
            if old is not None:
                self._session_hash_state[session_id] = old[:start] + old[end:]
            remaining = self._session_hash_state.get(session_id)
            if remaining:
                self._lru.touch(session_id)
                self._lru.set_hash_count(session_id, len(remaining))
        else:
            evicted_hashes = {s.block_hash for s in states}
            old = self._session_hash_state.get(session_id)
            if old is not None:
                self._session_hash_state[session_id] = [s for s in old if s.block_hash not in evicted_hashes]
            remaining = self._session_hash_state.get(session_id)
            if remaining:
                self._lru.touch(session_id)
                self._lru.set_hash_count(session_id, len(remaining))

        logger.debug(
            "SSM: evict work session=%s hbm_only=%d hbm_and_remote=%d session_op=%s",
            session_id,
            len(hbm_only_work),
            len(hbm_and_remote_work),
            is_session_op,
        )
        return {"hbm_only_work": hbm_only_work, "hbm_and_remote_work": hbm_and_remote_work}

    def process_prefetch_hashes(
        self,
        session_id: str,
        block_hashes: list[BlockHash],
    ) -> None:
        """Restore prefetched hashes and reactivate their offloaded refs."""
        if not block_hashes:
            return
        reset_count = 0
        not_found_count = 0
        for h in block_hashes:
            state = self._hash_state.get(h)
            if state is None:
                not_found_count += 1
                continue
            if session_id in state.offloaded_sessions:
                state.add_ref(session_id)
                reset_count += 1
        logger.debug(
            "SSM: prefetch restore session=%s restored=%d total=%d", session_id, reset_count, len(block_hashes)
        )
        if not_found_count:
            logger.debug("SSM: prefetch hashes missing session=%s count=%d", session_id, not_found_count)
        if self._lru.is_managed(session_id):
            self._lru.touch(session_id)

    def _try_evict_if_needed(self) -> None:
        """Proactively evict inactive sessions down to the low watermark.

        Trigger: ``len(lru) >= max_sessions`` (high watermark). Once
        triggered, drives one session per iteration until the LRU reaches
        the low watermark (``max_sessions * evict_low_ratio``). Every selected
        state releases the current session's reference, including hashes
        shared with active sessions; the shared data remains available to
        the other sessions.
        """
        if not self._lru.is_full():
            return

        remaining_budget = len(self._lru)
        while len(self._lru) > self._evict_low_watermark and remaining_budget > 0:
            remaining_budget -= 1
            candidates = self._lru.get_evict_candidates(
                count=1,
                active_session_ids=self._active_session_ids,
            )
            if not candidates:
                return
            sid = candidates[0]

            logger.debug(
                "SSM: evict lru=%d low_watermark=%d max_sessions=%d session=%s",
                len(self._lru),
                self._evict_low_watermark,
                self._lru.max_sessions,
                sid,
            )

            # 1. slice states (whole session)
            states = self._session_hash_state.get(sid, [])
            if not states:
                self._session_hash_state.pop(sid, None)
                self._lru.remove(sid)
                continue

            # 2. classify + mutate state (pop _session_hash_state + remove LRU inside)
            evict_work = self.classify_evict_work(sid, states, is_session_op=True)
            hbm_only_work = evict_work["hbm_only_work"]
            hbm_and_remote_work = evict_work["hbm_and_remote_work"]

            # 3. SAM applies HBM + TTL
            freed_hashes: list[BlockHash] = []
            if self._apply_evict_kvblock_fn is not None:
                all_work = hbm_only_work + hbm_and_remote_work
                freed_hashes = self._apply_evict_kvblock_fn(sid, all_work, True) or []

            # 4. notify SPM (freed = exclusive hashes, safe to delete remote)
            if self._apply_evict_remote_cache_fn is not None and freed_hashes:
                self._apply_evict_remote_cache_fn(sid, freed_hashes)
