# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import lcm
from typing import Any

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size, resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, get_reusable_prefix_length
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from .coordinator import Coordinator
from .metadata import RequestPlan, StepPlan, WorkerReport

BlockPairs = dict[int, tuple[tuple[bytes, int], ...]]
LookupResult = tuple[int, dict[int, int]]


@dataclass(slots=True)
class _RequestState:
    request: Request
    prefill_end: int
    store_end: int = 0
    load_failed: bool = False
    confirmed_end: int = 0


class KVPoolScheduler:
    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, config: dict[str, Any]):
        self._config = config
        self._step_size, self._hash_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        self._workers = vllm_config.parallel_config.world_size
        self._lookahead = vllm_config.num_hash_lookahead_tokens
        dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self._page_sizes = {
            gid: resolve_dcp_kv_block_size(kv_cache_config.kv_cache_groups[gid], dcp_size)
            for gid in kv_cache_config.prefix_cacheable_group_ids
        }
        self._transfer_size = lcm(*self._page_sizes.values())
        self._partial_hashes = (
            not config["use_layerwise"]
            and (kv_cache_config.cache_hit_alignment_tokens or self._step_size) < self._transfer_size
        )
        self._discard_tail = config["discard_partial_chunks"] or self._partial_hashes
        self._coordinator = Coordinator(
            kv_cache_config,
            self._hash_size,
            self._transfer_size,
            dcp_size,
            alignment=self._hash_size if self._partial_hashes else self._transfer_size,
            num_hash_lookahead_tokens=self._lookahead,
        )
        self._key_templates: dict[int, tuple[tuple[str, str], ...]] = {}
        self._lookup_keys: Callable[[Sequence[str]], Sequence[bool]] | None = None
        groups = kv_cache_config.kv_cache_groups
        private_groups = len(kv_cache_config.prefix_cacheable_group_ids) != len(groups)
        self._restart_step = self._transfer_size if private_groups else 1
        whole_lookup = (
            config["backend"] == "mooncake"
            if config["use_layerwise"]
            else not self._partial_hashes and self._discard_tail
        )
        self._lookup_unit = self._transfer_size if private_groups or whole_lookup else self._hash_size
        self._dense = not private_groups and all(group.manager_cls is FullAttentionManager for group in groups)
        self._checkpoint_window = max(
            (g.sliding_window_reach for g in kv_cache_config.prefix_cacheable_groups), default=0
        )
        self._host_group = next((i for i, group in enumerate(groups) if group.host_resident), None)
        self._invalidate_request = (
            not config["use_layerwise"]
            and not config["load_async"]
            and (config["backend"] == "memcache" or self._partial_hashes)
        )
        self._finish_catchup = (
            config["can_store"]
            and not config["use_layerwise"]
            and (self._lookahead > 0 or self._host_group is not None)
        )
        self._states: dict[str, _RequestState] = {}
        self._candidates: dict[str, tuple[int, LookupResult]] = {}
        self._loads: dict[str, RequestPlan] = {}
        self._receiving: set[str] = set()
        self._finished_stores: list[RequestPlan] = []
        self._next_event = 0
        self._confirmations: dict[int, tuple[_RequestState, int]] = {}
        self._pending: dict[int, tuple[int, dict[BlockPool, set[int]]]] = {}

    def bind_lookup(
        self, templates: dict[int, tuple[tuple[str, str], ...]], lookup: Callable[[Sequence[str]], Sequence[bool]]
    ):
        self._key_templates = templates
        self._lookup_keys = lookup

    def bind_kv_cache_manager(self, manager: KVCacheManager):
        self._managers = manager.coordinator.single_type_managers
        self._get_block_ids = manager.get_block_ids

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        req_id = request.request_id
        self._candidates.pop(req_id, None)
        state = self._states.get(req_id)
        # Core re-probes a preempted request before allocating its replacement table.
        if state is not None:
            self._states[req_id] = _RequestState(request, state.prefill_end, load_failed=state.load_failed)
        if not self._config["enable_lookup"] or request.skip_reading_external_kv or (state and state.load_failed):
            return 0, False
        reusable = get_reusable_prefix_length(request.num_tokens, self._lookahead)
        if reusable <= num_computed_tokens:
            return 0, False
        # Dense attention can read a whole last page and replay its last token.
        end = min(request.num_tokens if self._dense else reusable, len(request.block_hashes) * self._hash_size)
        if not self._config["use_layerwise"] and end < self._transfer_size:
            return 0, False
        observed: dict[int, dict[bytes, bool]] | None = {} if self._restart_step > 1 else None
        while True:
            end -= end % self._lookup_unit
            if end <= num_computed_tokens:
                return 0, False
            result = self._lookup_prefix(request, num_computed_tokens, end, observed)
            if result[0] % self._restart_step == 0:
                break
            # A shorter sparse state must itself exist at the restart boundary.
            end = result[0]
        matched = min(result[0], reusable) - num_computed_tokens
        if matched <= 0:
            return 0, False
        self._candidates[req_id] = num_computed_tokens, result
        return matched, self._config["load_async"]

    def _lookup_prefix(
        self, request: Request, local_tokens: int, end: int, observed: dict[int, dict[bytes, bool]] | None
    ) -> LookupResult:
        if self._lookup_keys is None:
            raise RuntimeError("AscendStore lookup requires the worker's key templates")
        block_hashes = request.block_hashes
        hits: set[tuple[int, bytes]] = set()
        for group_id, positions in self._coordinator.lookup_positions(local_tokens, end).items():
            templates = self._key_templates[group_id]
            if not positions or not templates:
                continue
            hashes = [block_hashes[key_end // self._hash_size - 1] for _, key_end in positions]
            cached = observed.setdefault(group_id, {}) if observed is not None else None
            if cached:
                hits.update((group_id, value) for value in hashes if cached.get(value))
                hashes = [value for value in hashes if value not in cached]
                if not hashes:
                    continue
            keys = [prefix + value + suffix for value in map(bytes.hex, hashes) for prefix, suffix in templates]
            try:
                present = self._lookup_keys(keys)
            except Exception:
                logger.exception("AscendStore lookup failed for cache group %d", group_id)
                return 0, {}
            if len(present) != len(keys):
                continue
            width = len(templates)
            for start, block_hash in zip(range(0, len(keys), width), hashes):
                hit = all(present[start : start + width])
                if cached is not None:
                    cached[block_hash] = hit
                if hit:
                    hits.add((group_id, block_hash))
        return self._coordinator.lookup(block_hashes, local_tokens, end, request.num_tokens, hits)

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int):
        req_id = request.request_id
        state = self._states.get(req_id)
        if state is None:
            state = self._states[req_id] = _RequestState(request, request.num_tokens)
        else:
            state.prefill_end = request.num_tokens
        candidate = self._candidates.pop(req_id, None)
        if not num_external_tokens:
            return
        assert candidate is not None
        local, result = candidate
        assert local + num_external_tokens == min(
            result[0], get_reusable_prefix_length(request.num_tokens, self._lookahead)
        )
        positions = self._coordinator.load_positions(request.block_hashes, local, result, request.num_tokens)
        loads = {}
        for group_id, pages in positions.items():
            table = blocks.blocks[group_id]
            pairs = []
            for index, key_end in pages:
                block = table[index]
                if block.is_null:
                    continue
                pairs.append((request.block_hashes[key_end // self._hash_size - 1], block.block_id))
            loads[group_id] = tuple(pairs)
        invalidate = None
        if self._invalidate_request:
            invalidate = tuple(b.block_id for b in blocks.blocks[0] if not b.is_null) if len(blocks.blocks) == 1 else ()
        self._loads[req_id] = RequestPlan(req_id, loads, {}, invalidate_on_load=invalidate)
        if self._config["load_async"]:
            self._receiving.add(req_id)
        state.store_end = result[0]
        state.confirmed_end = 0 if self._config["kv_role"] == "kv_consumer" else result[0]

    def build_connector_meta(self, output: SchedulerOutput) -> StepPlan:
        loads = [
            plan
            for req_id, plan in self._loads.items()
            if self._config["load_async"] or req_id in output.num_scheduled_tokens
        ]
        plans = [*self._finished_stores, *loads]

        handoff = output.kv_connector_block_state
        progress = {}
        first_event = self._next_event
        try:
            if self._config["can_store"] and handoff is not None:
                for req_id in handoff.req_ids:
                    state = self._states.get(req_id)
                    if state is None or req_id in self._loads:
                        continue
                    scheduled = output.num_scheduled_tokens.get(req_id, 0)
                    entries = handoff.boundary_state_offloads.get(req_id, ())
                    if not scheduled and (not entries or self._config["use_layerwise"]):
                        continue
                    end = state.request.num_computed_tokens + scheduled
                    progress[req_id], plan = self._plan_store(
                        state, end, entries, handoff.resolve_block_ids, source_ready=not scheduled
                    )
                    if plan is not None:
                        plans.append(plan)
            step = StepPlan(tuple(plans))
        except BaseException:
            for event_id in range(first_event, self._next_event):
                self._release(event_id)
            raise
        self._finished_stores.clear()
        for load in loads:
            del self._loads[load.request_id]
        for req_id, end in progress.items():
            self._states[req_id].store_end = end
        return step

    def _plan_store(
        self,
        state: _RequestState,
        end: int,
        handoffs: Sequence[tuple[int, int, int]],
        block_ids_for: Callable[[str], tuple[list[int], ...]],
        *,
        source_ready: bool = True,
    ) -> tuple[int, RequestPlan | None]:
        whole_prefix = not self._config["use_layerwise"] and (not handoffs or not source_ready)
        end, positions, checkpoints = self._store_range(state, end, handoffs, whole_prefix)
        request = state.request
        tails = {}
        if positions and not (self._discard_tail or self._partial_hashes or self._config["use_layerwise"] or handoffs):
            for gid, size in self._page_sizes.items():
                page, tail = divmod(end, size)
                key_end = (page + 1) * size
                if tail and key_end <= len(request.block_hashes) * self._hash_size and end > state.confirmed_end:
                    tails[gid] = request.block_hashes[key_end // self._hash_size - 1], tail, size
                    positions[gid] = (*positions[gid], (page, key_end))
        if not any(positions.values()):
            return end, None
        block_ids = block_ids_for(request.request_id)
        stores = {}
        by_pool: dict[BlockPool, set[int]] = defaultdict(set)
        for group, pages in positions.items():
            table = block_ids[group]
            group_checkpoints = checkpoints.get(group, {})
            pool = self._managers[group].block_pool
            pairs = []
            for page, key_end in pages:
                if key_end > len(request.block_hashes) * self._hash_size:
                    continue
                block = group_checkpoints.get(key_end)
                if block is None:
                    block = table[page]
                if block != pool.null_block.block_id:
                    pairs.append((request.block_hashes[key_end // self._hash_size - 1], block))
                    by_pool[pool].add(block)
            if pairs:
                stores[group] = tuple(pairs)
        if not stores:
            return end, None
        event_id = self._retain(by_pool)
        if whole_prefix:
            self._confirmations[event_id] = state, end
        return end, RequestPlan(request.request_id, {}, stores, event_id, source_ready, store_tails=tails or None)

    def _store_range(
        self, state: _RequestState, end: int, handoffs: Sequence[tuple[int, int, int]], whole_prefix: bool
    ):
        request = state.request
        end = min(end, request.num_tokens)
        if not self._config["save_decode_cache"]:
            end = min(end, state.prefill_end)
        prefill_done = end >= state.prefill_end
        hashed = len(request.block_hashes) * self._hash_size
        if self._partial_hashes and (prefill_done or handoffs):
            end = min(end, hashed)
        elif self._discard_tail or self._partial_hashes or end // self._transfer_size > hashed // self._transfer_size:
            end = min(end, hashed) // self._transfer_size * self._transfer_size
        if self._host_group is not None:
            host = self._managers[self._host_group]
            durable = host.coordinator.request_states.get(request.request_id)
            end = min(end, durable.ready_prefix_pages * host.block_size if durable else 0)
        lower_bound = state.prefill_end if self._config["kv_role"] == "kv_consumer" else 0
        start = max(state.store_end, lower_bound)
        checkpoints: dict[int, dict[int, int]] = {}
        earliest = end
        for group, block, boundary in handoffs:
            if lower_bound < boundary <= end and boundary % self._hash_size == 0:
                checkpoints.setdefault(group, {})[boundary] = block
                earliest = min(earliest, boundary)
        if checkpoints:
            # A late checkpoint needs its companion attention pages even if the Store cursor has passed it.
            earliest = max(0, earliest - max(1, self._checkpoint_window))
            start = min(start, earliest - earliest % self._step_size)
        elif end <= start:
            return state.store_end, {}, {}
        if whole_prefix:
            # A later job can be scheduled before the previous PUT reports a failure.
            start = min(start, state.confirmed_end)
        positions = self._coordinator.store_positions(
            start,
            end,
            request.num_prompt_tokens,
            checkpoints=checkpoints,
            shared_prefix_boundary=request.shared_prefix_boundary,
        )
        return max(state.store_end, end), positions, checkpoints

    def register_finished_partial_tail(
        self, request: Request, block_ids: tuple[list[int], ...], partial_tail_offloads: Sequence[tuple[int, int, int]]
    ) -> bool:
        state = self._states.get(request.request_id)
        if not state or self._config["use_layerwise"] or self._config["kv_role"] == "kv_consumer":
            return False
        if partial_tail_offloads:
            boundary = min(state.prefill_end, max(k for _, _, k in partial_tail_offloads))
            end, plan = self._plan_store(state, boundary, partial_tail_offloads, lambda _: block_ids)
            if plan is not None:
                self._finished_stores.append(plan)
                state.store_end = end
        return False

    def _retain(self, by_pool: dict[BlockPool, set[int]]) -> int:
        touched = {}
        try:
            for pool, ids in by_pool.items():
                blocks = [pool.blocks[i] for i in ids]
                touched[pool] = blocks, [block.ref_cnt for block in blocks]
                pool.touch(blocks)
        except BaseException:
            for pool, (blocks, before) in touched.items():
                pool.free_blocks(block for block, refs in zip(blocks, before) if block.ref_cnt > refs)
            raise
        event_id = self._next_event
        self._next_event += 1
        self._pending[event_id] = self._workers, by_pool
        return event_id

    def _release(self, event_id: int):
        self._confirmations.pop(event_id, None)
        _, by_pool = self._pending.pop(event_id)
        for pool, ids in by_pool.items():
            pool.free_blocks(pool.blocks[i] for i in ids)

    def update_connector_output(self, output: KVConnectorOutput):
        failed = self._receiving.intersection(output.failed_recving)
        if output.invalid_block_ids:
            # Flat failed block IDs are used only by a single-group connector.
            tables = self._managers[0].req_to_blocks
            for req_id in self._receiving:
                if any(block.block_id in output.invalid_block_ids for block in tables.get(req_id, ())):
                    failed.add(req_id)
        for req_id in failed:
            state = self._states.get(req_id)
            if state is not None:
                self._states[req_id] = _RequestState(state.request, state.prefill_end, load_failed=True)
        self._receiving.difference_update(output.finished_recving or ())
        report = output.kv_connector_worker_meta
        if isinstance(report, WorkerReport):
            for event_id in report.failed_store_events:
                self._confirmations.pop(event_id, None)
            for event_id, workers in report.completed_store_events.items():
                remaining, by_pool = self._pending[event_id]
                if workers == remaining:
                    if confirmed := self._confirmations.get(event_id):
                        state, end = confirmed
                        state.confirmed_end = max(state.confirmed_end, end)
                    self._release(event_id)
                elif 0 < workers < remaining:
                    self._pending[event_id] = remaining - workers, by_pool
                else:
                    raise ValueError(
                        f"Store event {event_id} got {workers} acknowledgements with {remaining} outstanding"
                    )

    def request_finished(self, request: Request) -> tuple[bool, None]:
        req_id = request.request_id
        state = self._states.get(req_id)
        if self._finish_catchup and state is not None and req_id not in self._receiving:
            # The last sampled token may complete a hash for KV computed by the final forward.
            in_flight = request.num_in_flight_tokens - request.num_stale_output_tokens
            completed = request.num_computed_tokens - in_flight
            _, plan = self._plan_store(state, completed, (), self._get_block_ids)
            if plan is not None:
                self._finished_stores.append(plan)
        self._states.pop(req_id, None)
        self._candidates.pop(req_id, None)
        if not self._config["load_async"]:
            self._loads.pop(req_id, None)
            self._receiving.discard(req_id)
        return False, None

    def has_pending_push_work(self) -> bool:
        return bool(self._pending or self._receiving)

    def prepare_reset(self, pool: BlockPool | None) -> bool:
        self._candidates.clear()
        # All writers acknowledge only after their SDK operation has finished.
        if self._pending:
            return False
        if self._receiving and (pool is None or pool.num_gpu_blocks - pool.get_num_free_blocks() != 1):
            return False
        self._receiving.clear()
        self._loads.clear()
        return True

    def has_pending_block_frees(self) -> bool:
        pins = Counter((pool, i) for _, pools in self._pending.values() for pool, ids in pools.items() for i in ids)
        return any(pool.blocks[i].ref_cnt == refs for (pool, i), refs in pins.items())
