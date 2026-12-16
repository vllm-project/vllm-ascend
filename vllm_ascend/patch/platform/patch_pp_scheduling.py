# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backport vllm-project/vllm#68614 for the 0.34 batch queue.

Keep the changes local to the standard PP scheduler. The original core still
owns input ordering, execution and output handling on other configurations.
"""

from __future__ import annotations

import itertools
import time
import weakref
from functools import wraps
from typing import TYPE_CHECKING, Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine import core as engine_core
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.ascend_config import get_ascend_config

if TYPE_CHECKING:
    from concurrent.futures import Future

    from vllm.v1.core.sched.output import SchedulerOutput

_INPUT_POLL_INTERVAL_S = 0.001


def _needs_no_more_steps(request: Request) -> bool:
    # Match v0.34 Scheduler.schedule: even with every draft rejected, the
    # outstanding step produces one token. Do not stall a later PP decode.
    return (
        request.num_output_placeholders > 0
        and request.num_computed_tokens + 2 - request.num_output_placeholders
        >= request.num_prompt_tokens + request.max_tokens
    )


class _PrefillCap:
    """Limit a step to its share of outstanding uncached work plus decode."""

    def __init__(self, scheduler: Scheduler, min_tokens: int):
        self.min_tokens = min_tokens
        self.pp_size = scheduler.parallel_config.pipeline_parallel_size
        self.cache = scheduler.kv_cache_manager
        self.probe_groups = [
            manager.kv_cache_group_id
            for manager in self.cache.coordinator.single_type_managers
            if isinstance(manager, FullAttentionManager) and manager.block_size == self.cache.block_pool.hash_block_size
        ]
        # Never keep a finished request alive just to cache its prefix estimate.
        self._hits = weakref.WeakKeyDictionary[Request, tuple[int, int, int]]()

    def _extend_prefix(self, request: Request, tokens: int) -> int:
        if not self.probe_groups or not self.cache.prefix_cache_lookup_enabled(request):
            return tokens
        pool = self.cache.block_pool
        size = pool.hash_block_size
        hashes = request.block_hashes
        # Reserve the last token for recomputation even on a full hit.
        end = min(len(hashes), (request.num_tokens - 1) // size)
        index = tokens // size
        while index < end and pool.get_cached_block(hashes[index], self.probe_groups):
            index += 1
        return index * size

    def _cached_tokens(self, request: Request) -> int:
        previous = self._hits.get(request)
        if previous is not None and previous[0] == request.num_tokens:
            _, hit, prefix = previous
            if self._extend_prefix(request, prefix) == prefix:
                return hit
        hit = self.cache.get_num_cached_tokens(request)
        self._hits[request] = (request.num_tokens, hit, self._extend_prefix(request, hit))
        return hit

    def budget(self, scheduler: Scheduler, limit: int) -> int:
        queues = (scheduler.kv_holding_waiting, scheduler.waiting, scheduler.async_kv_waiting)
        prefill = sum(
            max(0, req.num_tokens - req.num_computed_tokens)
            for req in scheduler._inflight_prefills
            if req.status == RequestStatus.RUNNING
        )
        if not prefill and not any(queues):
            return limit
        decode = sum(
            1 + len(req.spec_token_ids)
            for req in scheduler.running
            if req.num_computed_tokens >= req.num_prompt_tokens and not _needs_no_more_steps(req)
        )
        for req in itertools.chain(*queues):
            if prefill >= limit * self.pp_size:
                return limit
            prefill += max(0, req.num_tokens - self._cached_tokens(req))
        cap = max(self.min_tokens, scheduler.num_prefill_lookahead, cdiv(prefill, self.pp_size))
        return min(limit, cap + decode)


class _PPState:
    """One state per scheduler, never shared across engines or DP ranks."""

    def __init__(self, scheduler: Scheduler, min_tokens: int):
        config = scheduler.scheduler_config
        self.admit = scheduler.parallel_config.data_parallel_size == 1
        self.idle: SchedulerOutput | None = None
        self.cap = None
        if (
            min_tokens
            and config.enable_chunked_prefill
            and not config.disable_chunked_mm_input
            and not scheduler.need_mamba_block_aligned_split
        ):
            self.cap = _PrefillCap(scheduler, min_tokens)

    def schedule(self, scheduler: Scheduler, throttle: bool) -> SchedulerOutput:
        # v0.34 has no per-call budget argument. Restore the engine's upper
        # bound even when a connector or a scheduler extension raises.
        limit = scheduler.max_num_scheduled_tokens
        try:
            if self.cap is not None and limit > 0:
                scheduler.max_num_scheduled_tokens = self.cap.budget(scheduler, limit)
            output = scheduler.schedule(throttle)
        finally:
            scheduler.max_num_scheduled_tokens = limit
        if (
            self.admit
            and not output.total_num_scheduled_tokens
            and not any(
                scheduler.current_step < r.next_decode_eligible_step and not _needs_no_more_steps(r)
                for r in scheduler.running
            )
        ):
            self.idle = output
        return output


def _wait_for_add(core: EngineCore, future: Future[Any]) -> bool:
    """Follow EngineCoreProc input ordering, yielding a free PP slot on ADD."""
    if not isinstance(core, EngineCoreProc):
        return False
    poll = getattr(future, "poll", None)
    wait_briefly = getattr(future, "wait_briefly", None)
    if poll is None or wait_briefly is None:
        return False
    pending = core.input_queue.queue
    deadline = time.monotonic() + engine_core._INPUT_SPIN_DURATION_S
    while not core._deferred_inputs and not poll():
        if pending:
            req = core.input_queue.get_nowait()
            if req[0] not in engine_core._INPUTS_HANDLED_DURING_STEP:
                core._deferred_inputs.append(req)
                break
            core._handle_client_request(*req)
            if req[0] == EngineCoreRequestType.ADD:
                return True
        elif time.monotonic() < deadline:
            wait_briefly(pending, deadline)
        else:
            time.sleep(_INPUT_POLL_INTERVAL_S)
    return False


def _pp_step(core: EngineCore, state: _PPState):
    """v0.34 batch queue with upstream admission before popping the oldest batch."""
    queue = core.batch_queue
    assert queue is not None and len(queue) < core.batch_queue_size
    scheduler = core.scheduler
    executed = False
    deferred = None
    if state.idle is None and scheduler.has_requests():
        output = state.schedule(scheduler, core._should_throttle_prefills())
        with core.log_error_detail(output):
            execution = core.model_executor.execute_model(output, non_block=True)
        executed = not core.is_mm_encoder_only and output.total_num_scheduled_tokens > 0
        if core.is_pooling_model or not executed:
            future = execution
        elif not output.pending_structured_output_tokens:
            future = core.model_executor.sample_tokens(scheduler.get_grammar_bitmask(output), non_block=True)
        else:
            deferred = output
        if deferred is None:
            queue.appendleft((future, output, execution))
            if len(queue) < core.batch_queue_size and (executed or (state.idle is None and scheduler.has_requests())):
                return None, executed
    elif not queue:
        return None, False

    # v0.34 holds deferred sampling on the stack. It must finish before
    # returning to the caller, even if there is a free batch slot.
    if state.admit and deferred is None and len(queue) < core.batch_queue_size and _wait_for_add(core, queue[-1][0]):
        return None, executed

    future, output, exec_future = queue.pop()
    with core.capture_iteration_details(output) as details, core.log_error_detail(output):
        result = core._wait_for_output(future)
        if result is None:
            exec_future.result()
            raise RuntimeError("unexpected error")
    core._process_aborts_queue()
    if output.total_num_scheduled_tokens or output is state.idle:
        state.idle = None
    outputs = scheduler.update_from_output(output, result)
    core._attach_iteration_details(outputs, details)
    core._attach_weight_version(outputs)

    if deferred is not None:
        if core.check_for_draft_tokens:
            ids = core.model_executor.take_draft_token_ids()
            if ids is not None:
                scheduler.update_draft_token_ids_in_output(ids, deferred)
        future = core.model_executor.sample_tokens(scheduler.get_grammar_bitmask(deferred), non_block=True)
        queue.appendleft((future, deferred, execution))
    return outputs, executed


def _apply_patch() -> None:
    if hasattr(EngineCore, "_wait_for_new_request") or hasattr(Scheduler, "should_schedule"):
        return
    original_step = EngineCore.step_with_batch_queue
    if getattr(original_step, "_ascend_pp_scheduling", False):
        return
    original_add = Scheduler.add_request

    @wraps(original_add)
    def add_request(self, request):
        state = getattr(self, "_ascend_pp_state", None)
        if state is not None:
            state.idle = None
        return original_add(self, request)

    @wraps(original_step)
    def step_with_batch_queue(self):
        scheduler = self.scheduler
        if type(scheduler) not in (Scheduler, AsyncScheduler) or scheduler.parallel_config.pipeline_parallel_size == 1:
            return original_step(self)
        state = getattr(scheduler, "_ascend_pp_state", None)
        if state is None:
            state = _PPState(scheduler, get_ascend_config().scheduler_config.pp_microbatch_min_tokens)
            scheduler._ascend_pp_state = state
        if not state.admit and state.cap is None:
            return original_step(self)
        return _pp_step(self, state)

    step_with_batch_queue._ascend_pp_scheduling = True  # type: ignore[attr-defined]
    Scheduler.add_request = add_request
    EngineCore.step_with_batch_queue = step_with_batch_queue


_apply_patch()
