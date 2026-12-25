# mypy: ignore-errors
"""Balance scheduling patch.

Keeps running-request counts even across DP ranks: every step an all-gather
of each rank's ``len(running)`` runs once via ``BalanceScheduler.balance_gather``
(invoked from the engine core, NOT from inside ``schedule()``); if any rank
was at the running cap at the end of the previous step, every rank stops
admitting new WAITING requests (``any-rank-at-cap => global freeze``). Each
rank reaches that decision independently from the same gathered snapshot --
there is no leader. See ``docs/.../balance_schedule_refactor.md`` for the
design.

The copied ``schedule()`` retains the existing scheduling behavior with
version-specific upstream compatibility changes. The balance deltas are:
(1) the disabled-path early return that delegates to ``super()``,
(2) the ``balance_flag`` break inside the WAITING loop
(``any-rank-at-cap => global freeze``). The shared queue path uses
``if not request_queue: break`` so drained ranks stop before peeking an
empty waiting queue, including when every request is deferred. Both
supported vLLM refs expose ``schedule(throttle_prefills=False)``, so the
disabled fast path forwards that argument directly.

The engine-core side is NOT copied: ``BalanceDPEngineCoreProc`` hooks
``_has_global_unfinished_reqs`` (called every iteration by upstream's
``run_busy_loop`` on every non-idle path) to inject the DP group and run
``balance_gather`` once per step. The gather lives in the engine core, NOT
inside ``schedule()``: a rank that has drained its local requests never enters
``schedule()`` (it runs a dummy batch instead), so an ``all_gather`` in
``schedule()`` would be skipped by that rank while busy ranks call it -- a
collective mismatch that deadlocks.

The gather is hooked IMMEDIATELY AFTER ``super()._has_global_unfinished_reqs()``
(not inside ``_process_engine_step``). ``_has_global_unfinished_reqs`` is
itself a cross-rank collective (an all-reduce every 32 steps internally) and is
the only point in the busy loop that re-synchronizes ranks on wave/idle state.
Hooking gather right after it keeps the every-step all-gather in the same
lock-stepped region, so ranks enter the gather having just agreed on
``engines_running``. Hooking it earlier -- inside ``_process_engine_step``,
before that sync and before the idle ``continue`` gate -- decouples the gather
from the synchronization: at wave boundaries one rank can reach the gather
while another is still blocked in ``_process_input_queue`` or
``future.result()``, deadlocking the all-gather. The stuck EngineCore then
can't drain its worker shm channel, the worker's ``sample_tokens`` response
has nowhere to land, and after 60s the engine dies with
``RPC call to sample_tokens timed out``. ``_has_global_unfinished_reqs`` is
only called on iterations that did NOT take the idle ``continue``, so gather
is skipped consistently by every rank when all are idle -- no rank does an
extra gather.

The engine core class is swapped via the module-level ``DPEngineCoreProc``
reference. This works ONLY because upstream's ``run_engine_core`` resolves
that name at call time rather than binding it at import -- if upstream ever
switches to an import-time binding the swap silently stops taking effect, so
the call-time lookup is a load-bearing assumption. The swap is done ONLY when
balance scheduling is enabled (conditional activation, so balance does not
touch configs that don't use it, e.g. PD-disaggregated recompute).
"""

import time
from collections import deque
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist
import vllm.v1.core.sched.scheduler as _sched_mod
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import IterationDetails, KVConnectorBlockState, NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.request import Request, RequestStatus
from vllm.v1.utils import record_function_or_nullcontext

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.core.scheduler_output import make_cached_request_data, take_step_cache_operations
from vllm_ascend.utils import vllm_version_is


def _balance_scheduling_enabled(vllm_config) -> bool:
    # Primary source of truth is AscendConfig. The additional_config fallback
    # covers the startup window where AscendConfig may not yet be initialized
    # (see the TODO that used to live here); once AscendConfig init is moved
    # earlier it can go away.
    try:
        from vllm_ascend.ascend_config import get_ascend_config

        return bool(get_ascend_config().scheduler_config.enable_balance_scheduling)
    except Exception:
        pass
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    scheduler_config = additional_config.get("scheduler_config")
    if isinstance(scheduler_config, dict) and "enable_balance_scheduling" in scheduler_config:
        return bool(scheduler_config["enable_balance_scheduling"])
    if "enable_balance_scheduling" in additional_config:
        return bool(additional_config["enable_balance_scheduling"])
    return False


class BalanceScheduler(Scheduler):
    @wraps(Scheduler.__init__)
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        vllm_config = self.vllm_config
        short_request_first_config = init_ascend_config(vllm_config).scheduler_config.short_request_first_config
        if short_request_first_config.enabled:
            from vllm_ascend.core.short_request_first_scheduler import install_short_request_first_waiting_queue

            install_short_request_first_waiting_queue(
                self,
                threshold=short_request_first_config.threshold,
                long_max_wait_ms=short_request_first_config.long_max_wait_ms,
                short_queue_policy=short_request_first_config.short_queue_policy,
            )
        self._balance_enabled = _balance_scheduling_enabled(vllm_config)
        # Injected by BalanceDPEngineCoreProc._has_global_unfinished_reqs
        # before the first gather. Only used on the enabled path (balance
        # requires DP > 1).
        self.dp_group = None
        if self._balance_enabled:
            self.balance_queue = [
                torch.tensor([0], dtype=torch.int, device="cpu")
                for _ in range(self.vllm_config.parallel_config.data_parallel_size)
            ]

    def balance_gather(self):
        """All-gather per-rank running counts into ``self.balance_queue``.

        Called once per busy-loop iteration from
        ``BalanceDPEngineCoreProc._has_global_unfinished_reqs`` (immediately
        after the cross-rank all-reduce, which runs after ``schedule()`` +
        execute + ``update_from_output()``). This MUST be invoked on every
        rank every non-idle iteration, including dummy-batch iterations where
        a drained rank never enters ``schedule()`` --
        ``all_gather`` is a collective, so any rank skipping it deadlocks
        the busy ranks. Returns early when balance is disabled or the DP
        group has not been injected yet.
        """
        if not self._balance_enabled or self.dp_group is None:
            return
        running_tensor = torch.tensor([len(self.running)], dtype=torch.int, device="cpu")
        dist.all_gather(self.balance_queue, running_tensor, group=self.dp_group)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if not self._balance_enabled:
            return super().schedule(throttle_prefills)
        self.current_step += 1
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        iteration_details = None
        if (
            self.collect_stats and self.observability_config.enable_logging_iteration_details
        ) or self.vllm_config.profiler_config.profiler is not None:
            iteration_details = IterationDetails()

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        running_encoder_evictions: dict[str, list[tuple[str, int]]] = {}
        num_scheduled_encoder_inputs = 0
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        hold = None if vllm_version_is("0.35.0") else self.prefill_hold
        defer_prefills = (
            hold.hold if hold is not None else throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            if (
                request.num_output_placeholders > 0
                # Exclude placeholders and count the output guaranteed by in-flight
                # steps at the configured async depth.
                and request.num_computed_tokens
                + 1
                + self._min_in_flight_output_tokens(request)
                - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the in-flight steps reach request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # V2+PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            # Encoder inputs may still be in transit for a running chunk.
            if (
                self.ec_connector is not None
                and request.mm_features
                and not self.ec_connector.ensure_cache_available(
                    request, request.num_computed_tokens - request.num_output_placeholders
                )
            ):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
            )
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len - request.num_computed_tokens - self.num_sampled_tokens_per_step,
            )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            publication_inputs: list[int] | None = [] if self.is_mm_encoder_only else None
            external_load_encoder_input: list[int] = []
            duplicate_encoder_inputs: list[int] = []
            encoder_evictions: list[tuple[str, int]] = []
            encoder_compute_cost = 0
            new_cache_hits: list[int] | None = None
            if request.has_encoder_inputs:
                if vllm_version_is("0.35.0"):
                    (
                        encoder_inputs_to_schedule,
                        num_new_tokens,
                        new_encoder_compute_budget,
                        external_load_encoder_input,
                        duplicate_encoder_inputs,
                    ) = self._try_schedule_encoder_inputs(
                        request,
                        request.num_computed_tokens,
                        num_new_tokens,
                        encoder_compute_budget,
                        shift_computed_tokens=self.num_prefill_lookahead,
                    )
                else:
                    new_cache_hits = []
                    (
                        encoder_inputs_to_schedule,
                        num_new_tokens,
                        new_encoder_compute_budget,
                        external_load_encoder_input,
                        duplicate_encoder_inputs,
                        encoder_evictions,
                    ) = self._plan_encoder_inputs(
                        request,
                        request.num_computed_tokens,
                        num_new_tokens,
                        encoder_compute_budget,
                        shift_computed_tokens=self.num_prefill_lookahead,
                        publication_inputs=publication_inputs,
                        new_cache_hits=new_cache_hits,
                    )
                    encoder_compute_cost = encoder_compute_budget - new_encoder_compute_budget

            if vllm_version_is("0.35.0"):
                num_new_tokens = self._reserve_prefill_lookahead(request, request.num_computed_tokens, num_new_tokens)
            else:
                num_new_tokens = self._clip_prefill_chunk_end(request, request.num_computed_tokens, num_new_tokens)

            if num_new_tokens == 0:
                for input_id in new_cache_hits or ():
                    self.encoder_cache_manager.free_encoder_input(request, input_id)
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    # Check before removing the victim from the running queue.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break
                    if not vllm_version_is("0.35.0") and not self._connector_allows_preemption(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
                        # Remove the victim by index so the loop cursor can be
                        # corrected: ``self.running.remove`` shifts every request
                        # behind the victim one slot to the left, which would
                        # leave ``req_index`` pointing one element too far right
                        # and silently skip the rest of the running queue.
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            if (
                                not vllm_version_is("0.35.0")
                                and self.ec_connector is not None
                                and not self.is_encoder_decoder
                            ):
                                self.encoder_cache_manager.rollback_pending_loads(
                                    preempted_req, self.ec_connector.cancel_pending_load
                                )
                            scheduled_running_reqs.remove(preempted_req)
                            token_budget += num_scheduled_tokens.pop(preempted_req_id)
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            if not vllm_version_is("0.35.0"):
                                self.kv_cache_manager.evict_uncomputed_blocks(
                                    preempted_req_id, preempted_req.num_computed_tokens
                                )
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(preempted_req_id, None)
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i) for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                                if iteration_details is not None:
                                    num_scheduled_encoder_inputs -= len(preempted_encoder_inputs)
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if self.policy == SchedulingPolicy.PRIORITY and request.status == RequestStatus.PREEMPTED:
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit; it was removed from
                    # `self.running`, so `req_index` already points at the next.
                    continue
                if request.status == RequestStatus.RUNNING:
                    for input_id in new_cache_hits or ():
                        self.encoder_cache_manager.free_encoder_input(request, input_id)
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens + request.num_computed_tokens - request.num_tokens - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if publication_inputs and self.ec_connector is not None:
                self.ec_connector.commit_cache_publication(
                    request,
                    publication_inputs,
                    request.num_computed_tokens,
                    request.num_computed_tokens + num_new_tokens,
                )
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                if iteration_details is not None:
                    num_scheduled_encoder_inputs += len(encoder_inputs_to_schedule)
                if vllm_version_is("0.35.0"):
                    encoder_compute_budget = new_encoder_compute_budget
                else:
                    # Keep refunds from requests preempted during KV allocation.
                    encoder_compute_budget -= encoder_compute_cost
            if encoder_inputs_to_schedule or external_load_encoder_input:
                if vllm_version_is("0.35.0"):
                    self._allocate_encoder_inputs(
                        request,
                        (encoder_inputs_to_schedule or []) + external_load_encoder_input,
                        duplicate_encoder_inputs,
                    )
                else:
                    self._allocate_encoder_inputs(
                        request,
                        encoder_inputs_to_schedule or [],
                        external_load_encoder_input,
                        duplicate_encoder_inputs,
                        encoder_evictions,
                    )
                if self.policy == SchedulingPolicy.PRIORITY and encoder_evictions:
                    running_encoder_evictions[request.request_id] = encoder_evictions

        # Record the LoRAs of all running requests, including those not
        # scheduled in this step, which can join a later batch.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in self.running
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        stopped_on_kv = bool(preempted_reqs)
        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
            # Both supported versions prioritize waiting requests holding KV blocks.
            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()

            def _skip_request(from_queue) -> None:
                skipped = from_queue.pop_request()
                self.deferred_waiting.add(skipped)
                if self._holds_kv_blocks(skipped):
                    step_skipped_kv_holding.appendleft(skipped)
                else:
                    step_skipped_waiting.appendleft(skipped)

            while token_budget > 0:
                # Requests holding KV blocks are always drained first.
                request_queue = self.kv_holding_waiting or self.waiting
                if not request_queue:
                    break
                if len(self.running) == self.max_num_active_reqs:
                    break

                # Keep admission balanced across DP ranks: if any rank was at
                # the running cap after the previous step, stop admitting new
                # waiting requests on every rank.
                if max(t.item() for t in self.balance_queue) == self.max_num_running_reqs:
                    break

                request = request_queue.peek_request()
                request_id = request.request_id

                # try to promote blocked statuses while traversing skipped queue.
                if not self._handle_blocked_waiting_request(request):
                    _skip_request(request_queue)
                    continue

                if (
                    not vllm_version_is("0.35.0")
                    and request_queue is self.kv_holding_waiting
                    and not self._holds_kv_blocks(request)
                ):
                    # Its async KV load failed with no valid prefix, so
                    # _update_waiting_for_remote_kv freed its blocks.
                    self.waiting.prepend_request(request_queue.pop_request())
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    _skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                did_prefix_cache_lookup = False

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    did_prefix_cache_lookup = True
                    max_cache_hit_length = None
                    if not vllm_version_is("0.35.0") and self.prefill_chunk_alignment > 1:
                        # A one-token tail would run on the decode kernel.
                        max_cache_hit_length = max(0, request.get_max_cache_hit_length() - 1)
                    # Get locally-cached tokens.
                    hit_diverged = False
                    if self.connector is not None and self.has_mamba_layers and not vllm_version_is("0.35.0"):
                        # A lagging attention group cannot resume at the longest hit.
                        (
                            new_computed_blocks,
                            num_new_local_computed_tokens,
                            request.shared_prefix_boundary,
                            hit_diverged,
                        ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)
                    elif (
                        self.connector is not None
                        and self.has_mamba_layers
                        and isinstance(
                            self.kv_cache_manager.coordinator,
                            HybridKVCacheCoordinator,
                        )
                    ):
                        computed, per_group_hits = self.kv_cache_manager.coordinator.find_longest_cache_hit_per_group(
                            request.block_hashes,
                            request.num_tokens - 1 if max_cache_hit_length is None else max_cache_hit_length,
                        )
                        new_computed_blocks = self.kv_cache_manager.create_kv_cache_blocks(computed)
                        # NOTE(ZhanqiuHu): For Mamba hybrid models,
                        # num_new_local_computed_tokens should be the FA hit
                        # length. This value is passed to the connector's
                        # get_num_new_matched_tokens which computes:
                        # external = total - local_computed.
                        # Using the FA hit skips re-transferring FA blocks
                        # already cached on D-side. The Mamba state (always
                        # the last block) is transferred unconditionally by
                        # _apply_prefix_caching in nixl/worker.py.
                        num_new_local_computed_tokens = max(per_group_hits)
                        # Prefix-cache stats for this per-group lookup are
                        # recorded at admission together with the common path
                        # below; recording here as well would double count.
                    else:
                        (
                            new_computed_blocks,
                            num_new_local_computed_tokens,
                            request.shared_prefix_boundary,
                        ) = self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
                            request, num_new_local_computed_tokens
                        )
                        if not vllm_version_is("0.35.0") and request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            _skip_request(request_queue)
                            continue

                        num_external_computed_tokens = ext_tokens

                        if hit_diverged and num_external_computed_tokens == 0:
                            # No transfer will supply the missing Mamba state.
                            (
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                                request.shared_prefix_boundary,
                            ) = self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)

                        connector_prefix_cache_queries = request.num_tokens - num_new_local_computed_tokens
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
                    assert num_computed_tokens <= request.num_tokens

                    # Skip request with pending mm encoding prefetches
                    if (
                        self.ec_connector is not None
                        and request.mm_features
                        and not self.ec_connector.ensure_cache_available(request, num_computed_tokens)
                    ):
                        _skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats is not None:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed. A streaming-input
                    # session resumes here too, carrying whatever media its
                    # latest chunk added, so this branch needs the same gate.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                    if (
                        self.ec_connector is not None
                        and request.mm_features
                        and not self.ec_connector.ensure_cache_available(request, num_computed_tokens)
                    ):
                        _skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                publication_inputs = [] if self.is_mm_encoder_only else None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                encoder_evictions = []
                new_encoder_compute_budget = encoder_compute_budget

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and (
                    num_computed_tokens < request.num_tokens - 1
                    if hold is not None
                    else request.num_computed_tokens == 0
                ):
                    # DP prefill balancing: async KV loads (the branch above) are
                    # allowed to start even on throttled steps, but committing new
                    # prefill compute is deferred to a cadence-aligned step.
                    break
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, token_budget)
                    assert num_new_tokens > 0

                    if self.need_mamba_block_aligned_split:
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            break

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        if vllm_version_is("0.35.0"):
                            (
                                encoder_inputs_to_schedule,
                                num_new_tokens,
                                new_encoder_compute_budget,
                                external_load_encoder_input,
                                duplicate_encoder_inputs,
                            ) = self._try_schedule_encoder_inputs(
                                request,
                                num_computed_tokens,
                                num_new_tokens,
                                encoder_compute_budget,
                                shift_computed_tokens=self.num_prefill_lookahead,
                            )
                        else:
                            (
                                encoder_inputs_to_schedule,
                                num_new_tokens,
                                new_encoder_compute_budget,
                                external_load_encoder_input,
                                duplicate_encoder_inputs,
                                encoder_evictions,
                            ) = self._plan_encoder_inputs(
                                request,
                                num_computed_tokens,
                                num_new_tokens,
                                encoder_compute_budget,
                                shift_computed_tokens=self.num_prefill_lookahead,
                                publication_inputs=publication_inputs,
                            )

                    if vllm_version_is("0.35.0"):
                        num_new_tokens = self._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
                    else:
                        num_new_tokens = self._clip_prefill_chunk_end(request, num_computed_tokens, num_new_tokens)
                    if (
                        request.has_encoder_inputs
                        and not self.scheduler_config.enable_chunked_prefill
                        and not self.is_mm_encoder_only
                        and 0 < num_new_tokens < request.num_tokens - num_computed_tokens
                        and not vllm_version_is("0.35.0")
                    ):
                        # Encoder cache pressure cannot split a prompt that requires full prefill.
                        num_new_tokens = 0
                    if num_new_tokens == 0:
                        if vllm_version_is("0.35.0"):
                            break
                        # Mismatch cleanup owns its references; encoder-decoder inputs have no cache hits.
                        if (
                            request.has_encoder_inputs
                            and not self.is_encoder_decoder
                            and request.request_id not in self.encoder_cache_mismatch_reqs
                        ):
                            self.encoder_cache_manager.free(request)
                        _skip_request(request_queue)
                        continue

                # During async KV load, no forward pass is run yet.
                # Allocate speculative lookahead slots later to avoid
                # mismatching local and remote block counts.
                limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
                effective_lookahead_tokens = 0 if limit_lookahead_tokens else self.num_lookahead_tokens

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if self.is_encoder_decoder and request.has_encoder_inputs and encoder_inputs_to_schedule:
                    num_encoder_tokens = sum(request.get_num_encoder_embeds(i) for i in encoder_inputs_to_schedule)

                num_recyclable_hit_blocks = 0
                if not vllm_version_is("0.35.0"):
                    num_recyclable_hit_blocks = self.kv_cache_manager.num_recyclable_hit_blocks(  # type: ignore[attr-defined]
                        new_computed_blocks
                    )
                reserved_blocks = 0
                if load_kv_async:
                    # An async load holds its blocks for the whole transfer with
                    # no forward progress and isn't preemptible here. Admit it
                    # only if it fits in (free - other in-flight reservations), to
                    # avoid deadlock and predictable preemptions.
                    reserved_blocks = self._inflight_prefill_reserved_blocks()
                    if not vllm_version_is("0.35.0"):
                        reserved_blocks += num_recyclable_hit_blocks

                skip_zeroing_group_ids = (
                    self.connector.get_loaded_kv_cache_group_ids_for_prefix(request, num_computed_tokens)
                    if load_kv_async and self.connector is not None and not vllm_version_is("0.35.0")
                    else ()
                )
                allocate_kwargs: dict[str, Any] = {
                    "num_new_computed_tokens": num_new_local_computed_tokens,
                    "new_computed_blocks": new_computed_blocks,
                    "num_lookahead_tokens": effective_lookahead_tokens,
                    "num_external_computed_tokens": num_external_computed_tokens,
                    "delay_cache_blocks": load_kv_async,
                    "skip_zeroing_group_ids": skip_zeroing_group_ids,
                    "num_encoder_tokens": num_encoder_tokens,
                    "full_sequence_must_fit": self.scheduler_reserve_full_isl,
                    "reserved_blocks": reserved_blocks,
                    "has_scheduled_reqs": bool(self.running),
                }
                if not vllm_version_is("0.35.0"):
                    allocate_kwargs["full_sequence_must_fit"] = self.scheduler_reserve_full_isl or load_kv_async
                    allocate_kwargs["num_decode_step_tokens"] = self._decode_step_tokens
                new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens, **allocate_kwargs)

                if new_blocks is None:
                    stopped_on_kv = True
                    # The request cannot be scheduled.

                    # On main, encoder-decoder requests have no allocation to release yet.
                    if request.has_encoder_inputs and (not self.is_encoder_decoder or vllm_version_is("0.35.0")):
                        self.encoder_cache_manager.free(request)
                    break

                if num_recyclable_hit_blocks:
                    for parked in self._parked_reservations:
                        self._reserve_parked(parked)

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if self.connector_prefix_cache_stats is not None and connector_prefix_cache_queries != 0:
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=request.num_preemptions > 0,
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(
                        request,
                        num_new_local_computed_tokens,
                    )

                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    self._reserve_parked(request)
                    _skip_request(request_queue)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                    if not vllm_version_is("0.35.0"):
                        self._sync_kv_load_blocks[request.request_id] = self.kv_cache_manager.get_block_ids_from_token(
                            request.request_id, num_new_local_computed_tokens
                        )
                if self.collect_stats:
                    request.record_event(EngineCoreEventType.SCHEDULED, scheduled_timestamp)
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(request_id)
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                # Keep promoted loads tracked until _update_after_schedule finishes the chunk.
                if num_computed_tokens + num_new_tokens < request.num_tokens or request in self._parked_reservations:
                    self._inflight_prefills.add(request)
                self._unreserve_parked(request)
                # Encoder-related.
                if publication_inputs and self.ec_connector is not None:
                    self.ec_connector.commit_cache_publication(
                        request, publication_inputs, num_computed_tokens, num_computed_tokens + num_new_tokens
                    )
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    if iteration_details is not None:
                        num_scheduled_encoder_inputs += len(encoder_inputs_to_schedule)
                    encoder_compute_budget = new_encoder_compute_budget
                if encoder_inputs_to_schedule or external_load_encoder_input:
                    if vllm_version_is("0.35.0"):
                        self._allocate_encoder_inputs(
                            request,
                            (encoder_inputs_to_schedule or []) + external_load_encoder_input,
                            duplicate_encoder_inputs,
                        )
                    else:
                        self._allocate_encoder_inputs(
                            request,
                            encoder_inputs_to_schedule or [],
                            external_load_encoder_input,
                            duplicate_encoder_inputs,
                            encoder_evictions,
                        )

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)
        if hold is not None and not defer_prefills:
            self.prefill_kv_stopped = stopped_on_kv

        if not vllm_version_is("0.35.0"):
            self.encoder_cache_manager.restore_unused_evictions(
                {
                    mm_hash: size
                    for request in preempted_reqs
                    for mm_hash, size in running_encoder_evictions.get(request.request_id, ())
                }
            )

        if self.ec_connector is not None and not vllm_version_is("0.35.0"):
            self.encoder_cache_manager.evict_unreferenced(self.ec_connector.take_evictable_items())

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(scheduled_running_reqs) <= len(self.running)

        # Construct the scheduler output.
        scheduled_new_reqs.extend(scheduled_resumed_reqs)
        scheduled_resumed_reqs.clear()
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids()
                if vllm_version_is("0.35.0")
                else req_to_new_blocks[req.request_id].get_block_ids(packed=True),
                req._all_token_ids,
                uses_mrope=self.model_uses_mrope,
            )
            for req in scheduled_new_reqs
        ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = make_cached_request_data(
                self,
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
                iteration_details=iteration_details,
            )

        schedule_metadata: dict[str, Any] = {}
        if iteration_details is not None:
            iteration_details.num_prefill_requests = len(num_scheduled_tokens) - iteration_details.num_decode_requests
            iteration_details.num_prefill_tokens = total_num_scheduled_tokens - iteration_details.num_decode_tokens
            iteration_details.num_encoder_inputs = num_scheduled_encoder_inputs
            iteration_details.num_encoder_output_tokens = self.max_num_encoder_input_tokens - encoder_compute_budget
        schedule_metadata["iteration_details"] = iteration_details

        # Drain every step, including without a connector, to avoid stale
        # Mamba boundary offers. Snapshot exact current block tables for the
        # connector before building its metadata on both supported vLLM lanes.
        kv_connector_block_state = None
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()
        if self.connector is not None:
            # A scheduled request can finish a cache chunk without allocating
            # new blocks. Resolve its current table only when the connector reads it.
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(req_id for req_id in boundary_state_offloads if req_id in self.requests)
            if vllm_version_is("0.35.0"):
                kv_connector_block_state = KVConnectorBlockState(
                    req_ids=block_state_req_ids,
                    resolve_block_ids=self.kv_cache_manager.get_block_ids,
                    boundary_state_offloads=boundary_state_offloads,
                )
            else:
                kv_connector_block_state = KVConnectorBlockState(
                    req_ids=block_state_req_ids,
                    resolve_block_ids=self.kv_cache_manager.get_block_ids,
                    boundary_state_offloads=boundary_state_offloads,
                    has_inflight_sync_kv_loads=bool(self._sync_kv_load_blocks),
                )

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None) if self.needs_kv_cache_zeroing else None
        )

        schedule_metadata.update(take_step_cache_operations(self))

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[len(num_scheduled_tokens)]

        scheduler_output_kwargs = dict(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            **schedule_metadata,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=new_block_ids_to_zero,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            has_sync_kv_loads=has_sync_kv_loads,
        )
        scheduler_output_kwargs["kv_connector_block_state"] = kv_connector_block_state
        scheduler_output = SchedulerOutput(**scheduler_output_kwargs)

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.ec_connector is not None:
            if not vllm_version_is("0.35.0"):
                # Commit only inputs that remain scheduled after same-step preemption.
                for req_id, input_ids in scheduler_output.scheduled_encoder_inputs.items():
                    request = self.requests[req_id]
                    for input_id in input_ids:
                        self.ec_connector.commit_local_encode(request, input_id)
            scheduler_output.ec_connector_metadata = self.ec_connector.build_connector_meta(scheduler_output)
        scheduler_output.kv_connector_block_state = None

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        if hold is not None:
            hold.on_scheduled(scheduler_output, self.requests)
        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        return scheduler_output


class BalanceDPEngineCoreProc(DPEngineCoreProc):
    """Minimal DP engine core hook for balance scheduling.

    The only thing balance scheduling needs from the engine core is the DP
    process group, which the scheduler uses for its per-step all-gather. The
    group is created in ``_init_data_parallel`` (during ``__init__``, before
    the scheduler exists) and the scheduler is created in ``EngineCore.__init__``,
    so both are present by the time the busy loop runs.

    The per-step gather is hooked via ``_has_global_unfinished_reqs`` (called
    every iteration by upstream's ``run_busy_loop`` on every non-idle path),
    NOT from inside ``schedule()``: a rank that has drained its local requests
    never enters ``schedule()`` (it runs a dummy batch instead), so an
    ``all_gather`` living in ``schedule()`` would be skipped by that rank while
    busy ranks call it -- a collective mismatch that deadlocks.

    Why ``_has_global_unfinished_reqs`` and not ``_process_engine_step``:
    ``_has_global_unfinished_reqs`` is itself a cross-rank collective (an
    all-reduce every 32 steps internally) and is the only point in the busy
    loop that re-synchronizes ranks on wave/idle state. Hooking the gather
    immediately after ``super()._has_global_unfinished_reqs()`` keeps the
    every-step all-gather in the same lock-stepped region, so ranks enter the
    gather having just agreed on ``engines_running``. Hooking it earlier --
    inside ``_process_engine_step``, before that sync and before the idle
    ``continue`` gate -- decouples the gather from the synchronization: at
    wave boundaries one rank can reach the gather while another is still
    blocked in ``_process_input_queue`` or ``future.result()``, deadlocking
    the all-gather. The stuck EngineCore then can't drain its worker shm
    channel, the worker's ``sample_tokens`` response has nowhere to land, and
    after 60s the engine dies with ``RPC call to sample_tokens timed out``.
    Because ``_has_global_unfinished_reqs`` is only called on iterations that
    did NOT take the idle ``continue``, gather is skipped consistently by
    every rank when all are idle -- no rank does an extra gather. This matches
    the pre-refactor copied ``run_busy_loop``, where gather sat right after
    the all-reduce (after schedule + execute + update_from_output).
    """

    def _has_global_unfinished_reqs(self, local_unfinished: bool) -> bool:
        result = super()._has_global_unfinished_reqs(local_unfinished)
        # Inject the DP group (idempotent) and refresh the cross-rank running
        # snapshot once per non-idle iteration. balance_gather is a no-op when
        # balance is disabled or dp_group is unset, so this is safe on every
        # path. MUST run immediately after the sync collective so ranks enter
        # the all-gather already aligned -- see class docstring.
        self.scheduler.dp_group = self.dp_group
        self.scheduler.balance_gather()
        return result


# The scheduler is constructed as ``Scheduler(...)`` from
# ``vllm.v1.core.sched.scheduler``. This takes effect when scheduler_cls is
# unset, covering ordinary synchronous, PD-prefill, and PD-mixed paths.
# Explicit scheduler_cls selections, such as recompute scheduling, bypass
# this module-level replacement.
_sched_mod.Scheduler = BalanceScheduler

# The patch for engine core has been moved to patch_engine_core.py
