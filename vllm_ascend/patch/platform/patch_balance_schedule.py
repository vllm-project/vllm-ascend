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
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import IterationDetails, KVConnectorBlockState, NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.metrics.stats import KV_FETCH_IN_PROGRESS, KV_FETCH_WAITING_TO_START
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
        # Delegate directly to upstream when balance scheduling is disabled.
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
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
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
        # Whether a request scheduled this step can use the drafts proposed after
        # it. Stays set if that request is preempted later in the step.
        drafts_needed = not self.can_skip_drafts
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False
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

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_running, num_waiting = self.get_request_counts()
        num_eligible_reqs = num_running + num_waiting
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the input budget so it never
            # cuts a request below max_num_batched_tokens / num requests.
            long_prefill_token_threshold = max(long_prefill_token_threshold, input_budget // num_eligible_reqs)

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break

            if self._needs_no_more_steps(request):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the in-flight steps reach request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            if (
                self.ec_connector is not None
                and request.mm_features
                and not self.ec_connector.ensure_cache_available(
                    request,
                    request.num_computed_tokens - request.num_output_placeholders,
                )
            ):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
            )
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len - request.num_computed_tokens - self.num_sampled_tokens_per_step,
            )

            # Apply Mamba alignment before encoder caps.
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
                #    models with Mamba prefix caching.
                # 5. Insufficient budget to keep a multi-module MTP prefill
                #    chunk out of the prefill-lookahead window.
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

                    if self.connector is not None and self.connector.has_pending_block_frees():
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
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_encoder_inputs = scheduled_encoder_inputs.get(preempted_req.request_id)
                        if (
                            preempted_encoder_inputs
                            and not self.is_encoder_decoder
                            and not self.encoder_cache_manager.try_rollback_allocations(
                                preempted_req, preempted_encoder_inputs
                            )
                        ):
                            # Let the scheduled encode run if another request
                            # in this step is relying on its output.
                            break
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
                            restored = num_scheduled_tokens.pop(preempted_req_id)
                            token_budget += restored
                            input_budget += restored + draft_slots
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            if preempted_encoder_inputs:
                                del scheduled_encoder_inputs[preempted_req_id]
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

                    self._preempt_request(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if self.policy == SchedulingPolicy.PRIORITY and request.status == RequestStatus.PREEMPTED:
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit (it just freed its blocks);
                    # it was removed from `self.running`, so `req_index`
                    # already points at the next one.
                    continue
                if request.status == RequestStatus.RUNNING:
                    for input_id in new_cache_hits or ():
                        self.encoder_cache_manager.free_encoder_input(request, input_id)
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            req_index += 1
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )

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

        max_loras = self.lora_config.max_loras if self.lora_config else 0

        def waiting_lora_blocked(request: Request) -> bool:
            return (
                request.lora_request is not None
                and len(scheduled_loras) == max_loras
                and request.lora_request.lora_int_id not in scheduled_loras
            )

        if not vllm_version_is("0.35.0") and self.lora_config and self.ec_connector is not None:
            self.ec_connector.set_waiting_lora_blocked(waiting_lora_blocked)

        stopped_on_kv = bool(preempted_reqs)
        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()
            step_skipped_async_kv: deque[Request] = deque()
            # Async loads started this step: newer than any block-holder.
            step_started_kv_loads: list[Request] = []

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                holds_blocks = self._holds_kv_blocks(request_to_skip)
                if holds_blocks and from_queue is not self.kv_holding_waiting:
                    step_started_kv_loads.append(request_to_skip)
                elif holds_blocks:
                    step_skipped_kv_holding.appendleft(request_to_skip)
                elif from_queue is self.async_kv_waiting:
                    step_skipped_async_kv.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            num_async_kv_loads = 0
            max_async_kv_loads = self.scheduler_config.max_async_kv_loads_per_step or float("inf")
            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = num_running >= self.max_num_active_reqs or token_budget <= 0
                if not loads_only:
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if not request_queue and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(take_async_kv)
                elif (
                    take_async_kv
                    and self.scheduler_config.max_num_inflight_kv_loads
                    and self._pause_state == PauseState.UNPAUSED
                ):
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    request_queue = self.async_kv_waiting
                else:
                    break
                if not request_queue or (not loads_only and input_budget <= draft_slots):
                    break
                # Keep admission balanced across DP ranks: freeze waiting admission when any rank is at running cap.
                if max(t.item() for t in self.balance_queue) == self.max_num_running_reqs:
                    break

                request = request_queue.peek_request()
                request_id = request.request_id

                ready_to_schedule = self._handle_blocked_waiting_request(request)
                if not ready_to_schedule:
                    skip_request(request_queue)
                    continue

                if request.num_stale_output_tokens and not request.drop_stale_output:
                    # Deliverable stale output still in flight: resuming now
                    # could resample a position that output later delivers.
                    # It drains within the pipeline depth.
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if self.lora_config and waiting_lora_blocked(request):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                did_prefix_cache_lookup = False

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    if request.resumable and self.num_hash_lookahead_tokens:
                        # Resident KV can retain a discarded streaming token's
                        # hash. Recomputing KV must use the current token sequence.
                        request.block_hashes.clear()
                        request.update_block_hashes()
                    did_prefix_cache_lookup = True
                    max_cache_hit_length = (
                        self.aux_output_connector.max_cache_hit(request)
                        if self.aux_output_connector is not None
                        else None
                    )
                    if not vllm_version_is("0.35.0") and self.prefill_chunk_alignment > 1:
                        # No one-token last chunk, as in _clip_prefill_chunk_end.
                        max_cache_hit_length = max(0, request.get_max_cache_hit_length(max_cache_hit_length) - 1)
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        hit_diverged,
                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write.
                        partial_tail = num_new_local_computed_tokens % self.block_size
                        block_aligned_local = num_new_local_computed_tokens - partial_tail
                        ext_tokens, load_kv_async = self.connector.get_num_new_matched_tokens(
                            request, block_aligned_local
                        )
                        if request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if not vllm_version_is("0.35.0") and self.ec_connector is not None and request.mm_features:
                            self.ec_connector.set_waiting_kv_lookup_blocked(request, ext_tokens is None)
                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

                        if self.prefix_replay_tokens and not (
                            ext_tokens
                            and (
                                self._load_restores_replay_window(request)
                                if vllm_version_is("0.35.0")
                                else self._load_restores_replay_window(request, block_aligned_local + ext_tokens)
                            )
                        ):
                            # DSV41 SWA bounded replay recomputes the hit's last
                            # window, from the block holding its first
                            # token; the sliding-window groups retire
                            # whole blocks below the window of the hit's
                            # next token. Hits end on a block boundary, or
                            # a hit ending one token short of one would
                            # retire the block the replay starts in. A load
                            # that carries the window replays nothing.
                            ext_tokens -= ext_tokens % self.block_size
                            load_kv_async = load_kv_async and ext_tokens > 0

                        if partial_tail and ext_tokens > partial_tail:
                            # Remote strictly exceeds the full local hit: drop the
                            # sub-block tail so no CoW is needed, and let the load
                            # cover it. Trim the partial block out of the local
                            # computed blocks so it is not adopted from the cache.
                            new_computed_blocks = self.kv_cache_manager.truncate_computed_blocks(
                                new_computed_blocks, block_aligned_local
                            )
                            num_new_local_computed_tokens = block_aligned_local
                            num_external_computed_tokens = ext_tokens
                        elif partial_tail:
                            # Remote does not exceed the full local hit: keep the
                            # local sub-block tail and load nothing external.
                            num_external_computed_tokens = 0
                            # Nothing to load remotely -> not an async-load step;
                            # clearing avoids the `load_kv_async` assert below.
                            load_kv_async = False
                        else:
                            num_external_computed_tokens = ext_tokens

                        if self.aux_output_connector is not None:
                            num_external_computed_tokens = self.aux_output_connector.cap_external_hit(
                                request,
                                num_new_local_computed_tokens,
                                num_external_computed_tokens,
                            )
                            load_kv_async &= num_external_computed_tokens > 0

                        if hit_diverged and num_external_computed_tokens == 0:
                            # No external tokens back the deeper local hit, so its
                            # resume boundary would have no valid Mamba state.
                            # Reconcile to the boundary every group agrees on.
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
                    # DSV41 SWA bounded replay: a KV load that carries the
                    # window is taken as is; any other hit no longer than the
                    # replayed window would be recomputed in full and save
                    # nothing.
                    window_loaded = bool(self.prefix_replay_tokens and num_external_computed_tokens) and (
                        self._load_restores_replay_window(request)
                        if vllm_version_is("0.35.0")
                        else self._load_restores_replay_window(request, num_computed_tokens)
                    )
                    if not window_loaded and 0 < num_computed_tokens <= self.prefix_replay_tokens:
                        new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                        num_new_local_computed_tokens = 0
                        num_external_computed_tokens = 0
                        connector_prefix_cache_hits = 0
                        num_computed_tokens = 0
                        load_kv_async = False

                    # Computed tokens after the replay rewind applied later by
                    # _mark_prefix_replay; must match its calculation.
                    # Used for the encoder-input and prefill-deferral checks.
                    effective_computed_tokens = num_computed_tokens
                    if not window_loaded:
                        effective_computed_tokens = max(0, num_computed_tokens - self.prefix_replay_tokens)
                    if (
                        not vllm_version_is("0.35.0")
                        and num_new_local_computed_tokens > 0
                        and self.kv_cache_manager.defers_hit(new_computed_blocks)
                    ):
                        skip_request(request_queue)
                        continue
                    if self._ec_transfer_pending(request, effective_computed_tokens):
                        skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats and request.num_preemptions <= 0:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                    self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START if load_kv_async else None)
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed. A streaming-input
                    # session resumes here too, carrying whatever media its
                    # latest chunk added, so this branch needs the same gate.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens
                    effective_computed_tokens = num_computed_tokens

                    if self._ec_transfer_pending(request, effective_computed_tokens):
                        skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                publication_inputs = [] if self.is_mm_encoder_only else None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                encoder_evictions = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # SWA bounded replay: recompute the tail of the hit without
                # rewriting its cached KV. An async load replays once the KV
                # has arrived (_update_waiting_for_remote_kv).
                num_replay_tokens = 0

                if (
                    load_kv_async and (num_async_kv_loads >= max_async_kv_loads or not self._admits_inflight_kv_load())
                ) or (loads_only and not load_kv_async):
                    # Past an async KV load limit, or needs a running slot while none
                    # is free. It waits at the head of its queue; others may admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and effective_computed_tokens < request.num_tokens - 1:
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    request_token_budget = min(token_budget, input_budget - draft_slots)
                    if did_prefix_cache_lookup:
                        # Fresh admission: local and/or sync external hit.
                        num_replay_tokens = self._mark_prefix_replay(request, num_computed_tokens, window_loaded)
                        num_computed_tokens -= num_replay_tokens
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens

                    # Pad new decode requests to uniform spec decoding size to
                    # preserve full cudagraph for this step.
                    # Not for diffusion where draft tokens can't be padded.
                    if (
                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                        and self.num_sampled_tokens_per_step > 0
                        and num_new_tokens == 1
                        and not prefill_scheduled
                        and (scheduled_running_reqs or num_computed_tokens > 0)
                    ):
                        padded_num_tokens = 1 + self.num_spec_tokens
                        # Pad only when there is room for the sampled token(s).
                        if (
                            num_computed_tokens + padded_num_tokens + self.num_sampled_tokens_per_step
                            <= self.max_model_len
                        ):
                            if padded_num_tokens > request_token_budget:
                                # Prefer to not schedule than schedule un-padded.
                                break
                            num_new_tokens = padded_num_tokens
                            pad_spec_decode = True

                    # delta for Ascend (vLLM #74164): keep padded spec-decode
                    # steps intact while still throttling ordinary prefills.
                    if not pad_spec_decode and 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    assert num_new_tokens > 0

                    # Apply Mamba alignment before encoder caps.
                    if self.need_mamba_block_aligned_split:
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            break
                        if pad_spec_decode and num_new_tokens != 1 + self.num_spec_tokens:
                            # Alignment clipped the placeholder rows. The split
                            # aligns prefill chunks, but the padded tail rows are
                            # speculative positions, not prefill tokens. A padded
                            # request must keep all 1 + num_spec rows or the
                            # sampler's row count stops matching its query rows,
                            # so drop the padding instead of shortening it.
                            num_new_tokens = 1
                            pad_spec_decode = False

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
                    ):
                        # Encoder cache pressure must not split a prompt that
                        # requires full prefill.
                        if vllm_version_is("0.35.0"):
                            self.encoder_cache_manager.free(request)
                        num_new_tokens = 0

                    if num_new_tokens == 0:
                        # Mismatch cleanup owns its references; encoder-decoder inputs have no cache hits.
                        if (
                            not vllm_version_is("0.35.0")
                            and request.has_encoder_inputs
                            and not self.is_encoder_decoder
                            and request.request_id not in self.encoder_cache_mismatch_reqs
                        ):
                            self.encoder_cache_manager.free(request)
                        # The request cannot be scheduled. Requeue it so it does
                        # not stall the requests behind it.
                        skip_request(request_queue)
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

                reserved_blocks = 0
                if load_kv_async:
                    # An async load holds its blocks for the whole transfer with
                    # no forward progress and isn't preemptible here. Admit it
                    # only if it fits in (free - other in-flight reservations)
                    # plus its own spec decode step blocks, to avoid deadlock and
                    # predictable preemptions.
                    reserved_blocks = self._inflight_prefill_reserved_blocks() + self._spec_decode_step_blocks

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_tokens_past_hit,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    skip_zeroing_group_ids=(
                        (
                            self.connector.get_loaded_kv_cache_group_ids(request)
                            if vllm_version_is("0.35.0")
                            else self.connector.get_loaded_kv_cache_group_ids_for_prefix(request, num_computed_tokens)
                        )
                        if load_kv_async and self.connector is not None
                        else ()
                    ),
                    num_encoder_tokens=num_encoder_tokens,
                    full_sequence_must_fit=self.scheduler_reserve_full_isl,
                    reserved_blocks=reserved_blocks,
                    has_scheduled_reqs=bool(self.running),
                )

                if new_blocks is None:
                    stopped_on_kv = True
                    # The request cannot be scheduled.

                    # On main, encoder-decoder requests have no allocation to release yet.
                    if request.has_encoder_inputs and (not self.is_encoder_decoder or vllm_version_is("0.35.0")):
                        self.encoder_cache_manager.free(request)
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    if not vllm_version_is("0.35.0") and load_kv_async and self.kv_checksum is not None:
                        self.kv_checksum.add_recv(request, num_computed_tokens, num_external_computed_tokens)
                    defer_load = (
                        load_kv_async and self.defer_async_loads and self.sched_step_seq > self.processed_step_seq
                    )
                    if defer_load:
                        request.last_sched_seq = self.sched_step_seq
                        self.deferred_loads[request_id] = (
                            self.sched_step_seq,
                            num_external_computed_tokens,
                            connector_prefix_cache_queries,
                            connector_prefix_cache_hits,
                        )
                    else:
                        self.connector.update_state_after_alloc(
                            request,
                            self.kv_cache_manager.get_blocks(request_id),
                            num_external_computed_tokens,
                        )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                        and not defer_load
                    ):
                        preempted = request.num_preemptions > 0
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=preempted,
                            # The connector knows the tier only after the load
                            # plan above exists.
                            hits_by_source=(
                                self.connector.get_external_cache_hit_sources(request, connector_prefix_cache_hits)
                                if connector_prefix_cache_hits and not preempted
                                else None
                            ),
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(request, num_new_local_computed_tokens)

                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    self._kv_transfer_req_ids.add(request.request_id)
                    num_async_kv_loads += 1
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
                    if self.aux_output_connector is not None:
                        self.aux_output_connector.request_loading(request, num_computed_tokens)
                    self._reserve_parked(request)
                    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                    skip_request(request_queue)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                if self.collect_stats:
                    request.record_event(EngineCoreEventType.SCHEDULED, scheduled_timestamp)
                # A resumed request is re-sent in full, like a new one: its
                # blocks were freed and its worker state dropped at preemption.
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(f"Invalid request status: {request.status}")
                scheduled_new_reqs.append(request)

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(request_id)
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                input_budget -= num_new_tokens + draft_slots
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                self._set_kv_fetch_stage(request, None)
                drafts_needed = drafts_needed or not self._drafts_unused(request, num_computed_tokens, num_new_tokens)
                if pad_spec_decode:
                    assert num_new_tokens == 1 + self.num_spec_tokens
                    scheduled_spec_decode_tokens[request_id] = [-1] * self.num_spec_tokens
                # Track requests still prefilling after this chunk. A promoted load
                # also stays tracked until _update_after_schedule drops it.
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
            for request in step_started_kv_loads:
                self.kv_holding_waiting.add_request(request)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if step_skipped_async_kv:
                self.async_kv_waiting.prepend_requests(step_skipped_async_kv)

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)
        if not vllm_version_is("0.35.0") and not defer_prefills:
            self.prefill_kv_stopped = stopped_on_kv

        if not vllm_version_is("0.35.0"):
            self.encoder_cache_manager.restore_unused_evictions(
                {
                    mm_hash: size
                    for request in preempted_reqs
                    for mm_hash, size in running_encoder_evictions.get(request.request_id, ())
                }
            )

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert input_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(self.running)

        # Construct the scheduler output.
        if vllm_version_is("0.35.0"):
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req.prefill_token_ids,
                    uses_mrope=self.model_uses_mrope,
                )
                for req in scheduled_new_reqs
            ]
        else:
            # Recomputing a failed KV load can roll a request back below them.
            strip_computed_prompt_embeds = self.connector is None or not self.recompute_kv_load_failures
            new_reqs_data = [
                NewRequestData.from_request(
                    req,
                    req_to_new_blocks[req.request_id].get_block_ids(),
                    req.prefill_token_ids,
                    uses_mrope=self.model_uses_mrope,
                    strip_computed_prompt_embeds=strip_computed_prompt_embeds,
                )
                for req in scheduled_new_reqs
            ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            # Bridge _make_cached_request_data signature differences across vLLM versions.
            cached_reqs_data = make_cached_request_data(
                self,
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
                iteration_details=iteration_details,
            )

        if iteration_details is not None:
            # Decode requests are counted in _make_cached_request_data()
            # Other scheduled requests - including new requests - are prefill
            iteration_details.num_prefill_requests = len(num_scheduled_tokens) - iteration_details.num_decode_requests
            iteration_details.num_prefill_tokens = total_num_scheduled_tokens - iteration_details.num_decode_tokens
            iteration_details.num_encoder_inputs = num_scheduled_encoder_inputs
            iteration_details.num_encoder_output_tokens = self.max_num_encoder_input_tokens - encoder_compute_budget

        # Mamba boundary states must be handed off with exact block ids;
        # they cannot be reconstructed from a connector's append-only block
        # table. Drained every step so stale offers cannot accumulate.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()

        kv_connector_block_state = None
        if self.connector is not None:
            # Any request scheduled this step can become a connector job now,
            # not only the ones that were allocated blocks: a store save lands
            # on the step that fills a block, which allocated none.
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(req_id for req_id in boundary_state_offloads if req_id in self.requests)
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=self.kv_cache_manager.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )

        step_cache_ops = take_step_cache_operations(self)

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[len(num_scheduled_tokens)]

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            iteration_details=iteration_details,
            preempted_req_ids=self.reset_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=has_sync_kv_loads,
            has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
            **step_cache_ops,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
            encoder_cache_events=self.encoder_cache_manager.take_events() or None,
            encoder_cache_epoch=self._encoder_cache_epoch,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            if not vllm_version_is("0.35.0") and self.kv_checksum is not None:
                self.kv_checksum.on_scheduled(scheduler_output, self.requests)
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.aux_output_connector is not None:
            scheduler_output.aux_output_connector_metadata = self.aux_output_connector.build_connector_meta(
                scheduler_output, self.requests
            )

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            if not vllm_version_is("0.35.0"):
                # Commit only inputs that remain scheduled after same-step preemption.
                for req_id, input_ids in scheduler_output.scheduled_encoder_inputs.items():
                    request = self.requests[req_id]
                    for input_id in input_ids:
                        self.ec_connector.commit_local_encode(request, input_id)
            scheduler_output.ec_connector_metadata = self.ec_connector.build_connector_meta(scheduler_output)

        # Connector-only block state must not be dispatched to workers.
        scheduler_output.kv_connector_block_state = None
        if not vllm_version_is("0.35.0"):
            scheduler_output.kv_checksums_to_send = None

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
# vLLM-Ascend's recompute, dynamic-batch, and profiling schedulers set
# scheduler_cls and correctly bypass this name.
_sched_mod.Scheduler = BalanceScheduler

# The patch for engine core has been moved to patch_engine_core.py
