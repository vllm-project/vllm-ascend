##
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
##

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, fields
from typing import Any

from vllm.config import SchedulerConfig, VllmConfig
from vllm.logger import logger
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import IterationDetails, KVConnectorBlockState, NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    SchedulingPolicy,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.utils import record_function_or_nullcontext

from vllm_ascend.ascend_forward_context import prefill_mc2_token_capacity, use_cann_megamoe
from vllm_ascend.core.dyntra_lb_scheduler import (
    DyntraLBPolicyMixin,
    print_scheduler_summary,
)
from vllm_ascend.core.scheduler_output import make_cached_request_data, take_step_cache_operations
from vllm_ascend.utils import get_ascend_config, is_decoder_append_prefill_scheduler, is_moe_model, vllm_version_is


@dataclass
class RecomputeSchedulerConfig(SchedulerConfig):
    scheduler_cls: str | type[object] = "vllm_ascend.core.recompute_scheduler.RecomputeScheduler"

    @classmethod
    def initialize_from_config(cls, vllm_config: VllmConfig):
        vllm_scheduler_config = vllm_config.scheduler_config
        scheduler_config = {
            field.name: getattr(vllm_scheduler_config, field.name)
            for field in fields(vllm_scheduler_config)
            if field.init
        }
        scheduler_config["scheduler_cls"] = (
            "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler"
            if vllm_scheduler_config.async_scheduling
            else "vllm_ascend.core.recompute_scheduler.RecomputeScheduler"
        )
        scheduler_config["max_model_len"] = vllm_config.model_config.max_model_len
        scheduler_config["is_encoder_decoder"] = vllm_config.model_config.is_encoder_decoder
        return cls(**scheduler_config)


@dataclass
class RecomputeReqInfo:
    request_id: str
    client_index: int


@dataclass
class RecomputeSchedulerOutput(SchedulerOutput):
    recomputed_reqs: list[RecomputeReqInfo] | None = None


def _breaks_decode_only_collective(
    remaining_tokens: int,
    mc2_capacity: int | None,
    max_step_tokens: int,
) -> bool:
    """Whether a request's remaining local prefill can never be scheduled safely.

    On a consumer-only node the decode ranks of an EP group run the
    small-batch MC2 collective, so a locally-prefilled request is safe only
    while every step it creates still selects that same collective. The
    last prompt token (``remaining_tokens == 1``) joins the decode graph,
    so it is always safe. Larger local prefills are safe only while prefill
    stays in MC2 (``mc2_capacity`` set) and the largest chunk a single step
    can take — ``min(remaining_tokens, max_step_tokens)`` — still fits the
    capacity: chunked prefill spreads the rest over later steps, each within
    the capacity. Past the capacity the rank selects the large-batch
    collective (AllToAllV or AllGather) while its decode-only peers select
    MC2, hanging HCCL.

    A step that is already too full for the request is the caller's separate
    check against the same capacity: it compares what this step would
    actually schedule, not the whole remaining prompt.
    """
    if remaining_tokens <= 1:
        return False
    if mc2_capacity is None:
        return True
    return min(remaining_tokens, max_step_tokens) > mc2_capacity


class RecomputeScheduler(Scheduler):
    """Use vLLM scheduling with best-effort decode-side preemption offload.

    This keeps a local copy of vLLM's schedule() only to pad the first decode
    request for stable Ascend speculative-decode graph shapes. Preempted KV is
    offloaded when possible; otherwise the request returns to P to redo
    prefill, or is aborted under o_proj TP.
    """

    prefill_capacity_bound: bool

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Filled by schedule() for waiting requests whose remaining local
        # prefill would break the decode-only collective; drained as request
        # errors in update_from_output().
        self._unprefilled_error_reqs: dict[str, RequestError] = {}

    def _is_pending_decoder_cache_rejection(self, request: Request) -> bool:
        """Hook for requests awaiting decoder-local cache-rejection output."""
        return False

    def _can_admit_local_prefix(self, request: Request, local_hits: int) -> bool:
        """Hook for decoder-local admission before connector lookup/allocation."""
        return True

    def _apply_load_balance_modifications(self) -> None:
        """Hook for DyntraLB to apply cross-rank scheduling decisions."""

    def _can_admit_waiting_request(self, request: Request) -> bool:
        """Hook for DyntraLB to filter waiting-request admission."""
        return True

    def _preempt_or_recompute(
        self,
        request: Request,
        timestamp: float,
        drop_stale_output: bool = False,
    ) -> bool:
        connector = self.connector
        preempt_hook = getattr(connector, "update_state_before_preempt", None) if connector is not None else None
        offloaded = False
        offload_raised = False
        if preempt_hook is not None:
            try:
                block_ids = self.kv_cache_manager.get_block_ids(request.request_id)
                offloaded = bool(
                    preempt_hook(
                        request,
                        block_ids,
                        request.num_computed_tokens,
                    )
                )
            except Exception:
                offload_raised = True
                logger.warning(
                    "KV offload raised before decode-side preemption: request_id=%s, num_computed_tokens=%d",
                    request.request_id,
                    request.num_computed_tokens,
                    exc_info=True,
                )

        if not offloaded:
            # Mirror the config gate: only a real split (size > 1) forbids the return to P.
            ftpc = get_ascend_config().finegrained_tp_config
            if ftpc.requires_graph(self.vllm_config):
                self._abort_request_for_fine_grained_tp(request)
                return False
            if not offload_raised:
                logger.warning(
                    "KV offload was unavailable or failed before decode-side "
                    "preemption; sending the request back to P for recomputation: "
                    "request_id=%s, num_computed_tokens=%d",
                    request.request_id,
                    request.num_computed_tokens,
                )
            self._finish_recomputed_request(request)
            return False

        super()._preempt_request(
            request,
            timestamp,
            drop_stale_output=drop_stale_output,
        )
        return True

    def _abort_request_for_fine_grained_tp(self, request: Request) -> None:
        """Abort a request that cannot be preempted while fine-grained TP is on.

        Fine-grained TP forbids the return to P for recomputation, so the
        request is aborted instead of being preempted. The abort is a
        preemption outcome of its own: the request never reaches
        ``Scheduler._preempt_request``, so the framework counter does not see
        it.
        """
        logger.error(
            "KV offload failed with fine-grained TP enabled; aborting the request instead "
            "of returning it to P for recomputation: request_id=%s, "
            "num_computed_tokens=%d",
            request.request_id,
            request.num_computed_tokens,
        )
        self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

    def _finish_recomputed_request(self, request: Request) -> None:
        self._recomputed_reqs.append(
            RecomputeReqInfo(
                request_id=request.request_id,
                client_index=request.client_index,
            )
        )
        finished_reqs = self.finish_requests(
            request.request_id,
            RequestStatus.FINISHED_ABORTED,
        )
        assert [(req.request_id, req.client_index) for req in finished_reqs] == [
            (request.request_id, request.client_index)
        ]
        logger.info(
            "[PD-RECOMPUTE] Finish_recomputed_request: back to P, request_id=%s, client_index=%s",
            request.request_id,
            request.client_index,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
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
        self._recomputed_reqs: list[RecomputeReqInfo] = []

        self._apply_load_balance_modifications()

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

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break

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
                #    models with mamba cache mode \"align\".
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
                    # Check before removing the victim or invoking offload/recompute.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break
                    if not vllm_version_is("0.35.0") and not self._connector_allows_preemption(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
                        # Record the index of the preemption victim to
                        # maintain accurate loop state.
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        # Decrement the loop cursor if the removed request
                        # preceded the current iteration, preventing the
                        # silent omission of the subsequent request.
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
                    logger.debug(
                        "[PD-RECOMPUTE] Try to preempt or recompute: preempted_req_id=%s, step=%d",
                        preempted_req.request_id,
                        self.current_step,
                    )
                    locally_preempted = self._preempt_or_recompute(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    if locally_preempted:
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
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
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

        stopped_on_kv = bool(preempted_reqs or self._recomputed_reqs)
        # PD-disagg deadlock guard is armed on consumer-only instances whose
        # decode ranks share an EP group: with the recompute scheduler's
        # DP-coordination skip, a locally-prefilled request would issue a
        # different MoE collective than the decode-only ranks and hang HCCL
        # (see the guard in the waiting-request loop below).
        reject_local_prefill = (
            self.vllm_config.kv_transfer_config is not None
            and self.vllm_config.kv_transfer_config.kv_role == "kv_consumer"
            and self.vllm_config.parallel_config.enable_expert_parallel
            and self.vllm_config.parallel_config.data_parallel_size > 1
            and is_moe_model(self.vllm_config)
            and get_ascend_config().scheduler_config.recompute_scheduler_enable
            and not getattr(get_ascend_config().scheduler_config, "decoder_append_prefill_enable", False)
            and not is_decoder_append_prefill_scheduler(getattr(self.scheduler_config, "scheduler_cls", None))
        )
        # The capacity gate mirrors the worker-side capacity sizing
        # (set_mc2_tokens_capacity: use_scheduler_capacity =
        # enable_prefill_mc2 or use_mega_moe). MegaMoe sizes its symmetric
        # buffer to the scheduler capacity and fails hard (no AllToAll
        # fallback) when a batch exceeds it, so the guard must use the same
        # value to decide which local-prefill chunks are safe to admit.
        prefill_mc2_capacity = (
            prefill_mc2_token_capacity(self.vllm_config, self.max_num_running_reqs)
            if reject_local_prefill and (get_ascend_config().enable_prefill_mc2 or use_cann_megamoe(self.vllm_config))
            else None
        )
        # Largest local-prefill chunk a single step can hand a request: a
        # fresh step's token budget, tightened by the long-prefill chunk
        # threshold when configured.
        fresh_step_budget = min(self.max_num_scheduled_tokens, input_budget - draft_slots)
        local_prefill_chunk_limit = fresh_step_budget
        if self.scheduler_config.long_prefill_token_threshold > 0:
            local_prefill_chunk_limit = min(
                local_prefill_chunk_limit, self.scheduler_config.long_prefill_token_threshold
            )
        # Next, schedule the WAITING requests.
        if not preempted_reqs and not self._recomputed_reqs and self._pause_state == PauseState.UNPAUSED:
            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()

            def skip_request(from_queue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                if self._holds_kv_blocks(request_to_skip):
                    step_skipped_kv_holding.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            while (self.waiting or self.kv_holding_waiting) and token_budget > 0:
                if input_budget <= draft_slots:
                    break
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break

                request_queue = self.kv_holding_waiting or self.waiting
                assert request_queue is not None

                request = request_queue.peek_request()
                request_id = request.request_id

                # try to promote blocked statuses while traversing skipped queue.
                if not self._handle_blocked_waiting_request(request):
                    skip_request(request_queue)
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

                if request.num_stale_output_tokens > 0 and not request.drop_stale_output:
                    # Deliverable stale output still in flight: resuming now
                    # could resample a position that output later delivers.
                    # It drains within the pipeline depth.
                    skip_request(request_queue)
                    continue

                if not self._can_admit_waiting_request(request):
                    skip_request(request_queue)
                    continue

                # delta for decoder_append_prefill: skip requests pending cache-miss rejection.
                if self._is_pending_decoder_cache_rejection(request):
                    skip_request(request_queue)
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
                    skip_request(request_queue)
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
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        hit_diverged,
                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

                    # delta for decoder_append_prefill: check local admission before connector lookup/allocation.
                    if not self._can_admit_local_prefix(request, num_new_local_computed_tokens):
                        skip_request(request_queue)
                        continue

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
                        if not vllm_version_is("0.35.0") and request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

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

                    # Skip request with pending mm encoding prefetches
                    if self._ec_transfer_pending(request, num_computed_tokens):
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
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens
                    if self._ec_transfer_pending(request, num_computed_tokens):
                        skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                publication_inputs = [] if self.is_mm_encoder_only else None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                encoder_evictions = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # PD-disagg deadlock guard: reject a request whose remaining
                # tokens would run as local prefill that would cross the MC2
                # capacity — either because no single step can keep its chunk
                # inside the capacity, or because this step's token total is
                # already too close to it. KV matching above already accounted
                # for the local prefix cache and connector-supplied tokens
                # (metadata-less store fills included), so what remains here
                # is exactly the local work; requests with a pending async KV
                # load are parked below, never rejected. Reject for the router
                # to resend via P. Within the documented prefill-MC2 contract
                # (max_num_batched_tokens <= tp_size * 512) the token budget
                # already keeps every step inside the capacity, so these
                # checks only fire when mnbt outgrew the per-rank MC2 limit.
                remaining_tokens = request.num_tokens - num_computed_tokens
                if (
                    reject_local_prefill
                    and remaining_tokens > 1
                    and not load_kv_async
                    and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                ):
                    # Chunk this step would actually schedule for the request:
                    # the remaining tokens clamped by this step's budget and
                    # the long-prefill threshold.
                    step_chunk = min(remaining_tokens, token_budget, local_prefill_chunk_limit)
                    if _breaks_decode_only_collective(
                        remaining_tokens,
                        prefill_mc2_capacity,
                        local_prefill_chunk_limit,
                    ) or (
                        prefill_mc2_capacity is not None
                        and self.max_num_scheduled_tokens - token_budget + step_chunk > prefill_mc2_capacity
                    ):
                        self._unprefilled_error_reqs[request_id] = RequestError(
                            code="validation_error",
                            message=(
                                "Request requires local prefill on a decode-only "
                                "(kv_consumer) instance, which cannot run here with "
                                "expert parallelism. Route the request through a "
                                "prefill instance and retry."
                            ),
                        )
                        logger.warning(
                            "[D_LOCAL_PREFILL_REJECTED] dp=%s request_id=%s prompt_len=%d "
                            "computed_tokens=%d remaining_tokens=%d mc2_capacity=%s "
                            "chunk_limit=%d: rejecting a request whose local prefill "
                            "would cross the MC2 capacity.",
                            self.vllm_config.parallel_config.data_parallel_rank,
                            request_id,
                            request.num_prompt_tokens,
                            num_computed_tokens,
                            remaining_tokens,
                            prefill_mc2_capacity,
                            local_prefill_chunk_limit,
                        )
                        skip_request(request_queue)
                        continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and num_computed_tokens < request.num_tokens - 1:
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    request_token_budget = min(token_budget, input_budget - draft_slots)
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens

                    # Pad new decode requests to uniform spec decoding size to
                    # preserve full cudagraph for this step.
                    # Not for diffusion where draft tokens can't be padded.
                    # No scheduled_running_reqs check: disaggregated D nodes never mix long prefills, so padding
                    # always pays off; that check only helps colocated P/D, where prefill_scheduled still guards us.
                    if (
                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                        and self.num_sampled_tokens_per_step > 0
                        and num_new_tokens == 1
                        and not prefill_scheduled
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

                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold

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
                        tokens_before_split = num_new_tokens
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            break
                        if pad_spec_decode and num_new_tokens != padded_num_tokens:
                            # Restore only draft slots clipped by Mamba, never an earlier chunk limit.
                            only_mamba_clipped = num_new_tokens < tokens_before_split == padded_num_tokens
                            if (
                                only_mamba_clipped
                                and num_computed_tokens > 0
                                and request.num_tokens == request.num_prompt_tokens
                                and not request.has_encoder_inputs
                                and not (
                                    self.mamba_shared_prefix_checkpoint
                                    and request.shared_prefix_boundary == request.num_prompt_tokens
                                )
                            ):
                                num_new_tokens = padded_num_tokens
                            else:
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

                skip_zeroing_group_ids: tuple[int, ...] = ()
                if load_kv_async and self.connector is not None:
                    if vllm_version_is("0.35.0"):
                        skip_zeroing_group_ids = self.connector.get_loaded_kv_cache_group_ids(request)
                    else:
                        skip_zeroing_group_ids = self.connector.get_loaded_kv_cache_group_ids_for_prefix(
                            request, num_computed_tokens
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
                    self.kv_cache_manager.record_prefix_cache_stats(request, num_new_local_computed_tokens)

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
                    skip_request(request_queue)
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
                input_budget -= num_new_tokens + draft_slots
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                if pad_spec_decode:
                    assert num_new_tokens == 1 + self.num_spec_tokens
                    scheduled_spec_decode_tokens[request_id] = [-1] * self.num_spec_tokens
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
        assert input_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(scheduled_running_reqs) <= len(self.running)

        # Construct the scheduler output.
        new_request_kwargs = {
            "uses_mrope": self.model_uses_mrope,
        }
        scheduled_new_reqs.extend(scheduled_resumed_reqs)
        scheduled_resumed_reqs.clear()
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids()
                if vllm_version_is("0.35.0")
                else req_to_new_blocks[req.request_id].get_block_ids(packed=True),
                req._all_token_ids,
                **new_request_kwargs,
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

        kv_connector_block_state = None
        # #51358 drains boundary offers even without a connector.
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

        schedule_metadata.update(take_step_cache_operations(self))

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[len(num_scheduled_tokens)]

        scheduler_output = RecomputeSchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            **schedule_metadata,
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
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            recomputed_reqs=self._recomputed_reqs or None,
            has_sync_kv_loads=has_sync_kv_loads,
            kv_connector_block_state=kv_connector_block_state,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.aux_output_connector is not None:
            scheduler_output.aux_output_connector_metadata = self.aux_output_connector.build_connector_meta(
                scheduler_output, self.requests
            )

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

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        if hold is not None:
            hold.on_scheduled(scheduler_output, self.requests)
        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        if getattr(self, "_enable_diagnostics", False):
            print_scheduler_summary(self, scheduler_output)
        return scheduler_output

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        outputs = super().update_from_output(
            scheduler_output,
            model_runner_output,
        )
        recomputed_by_client: dict[int, list[EngineCoreOutput]] = {}
        for req_info in getattr(scheduler_output, "recomputed_reqs", None) or []:
            logger.warning(
                "Recompute triggered for request %s.",
                req_info.request_id,
            )
            recomputed_by_client.setdefault(req_info.client_index, []).append(
                EngineCoreOutput(
                    request_id=req_info.request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.STOP,
                    stop_reason="recomputed",
                )
            )
        for client_index, recomputed_outputs in recomputed_by_client.items():
            client_outputs = outputs.setdefault(
                client_index,
                EngineCoreOutputs(),
            )
            client_outputs.outputs[0:0] = recomputed_outputs
        request_errors = getattr(self, "_unprefilled_error_reqs", None)
        if request_errors:
            self._unprefilled_error_reqs = {}
            error_reqs = self.finish_requests(set(request_errors), RequestStatus.FINISHED_ERROR)
            for request in error_reqs:
                client_outputs = outputs.setdefault(
                    request.client_index,
                    EngineCoreOutputs(),
                )
                client_outputs.outputs.append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                        error=request_errors.get(request.request_id),
                    )
                )
        return outputs


class AsyncRecomputeScheduler(AsyncScheduler, RecomputeScheduler):
    pass


class DyntraLBRecomputeScheduler(DyntraLBPolicyMixin, RecomputeScheduler):
    pass


class AsyncDyntraLBRecomputeScheduler(
    DyntraLBPolicyMixin,
    AsyncRecomputeScheduler,
):
    pass
