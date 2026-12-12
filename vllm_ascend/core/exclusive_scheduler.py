# SPDX-License-Identifier: Apache-2.0

"""Isolate long sparse-attention prefills in the GLM precision configuration."""

from itertools import chain, takewhile

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

_MAX_BATCHED_TOKENS = 64
_MAX_ACTIVE_REQUESTS = 4


class ExclusiveLongPrefillAsyncScheduler(AsyncScheduler):
    """Round-robin isolated long prefill forwards, interleaved with native decode/short batches."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.horizon = getattr(self.vllm_config.model_config.hf_text_config, "index_topk", None)
        conf = self.scheduler_config
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("Exclusive long prefill requires a model with positive index_topk.")
        if (
            not conf.enable_chunked_prefill
            or conf.policy != "fcfs"
            or conf.long_prefill_token_threshold
            or conf.long_prefill_token_threshold_adaptive
            or conf.max_num_batched_tokens != _MAX_BATCHED_TOKENS
            or self.max_num_scheduled_tokens != _MAX_BATCHED_TOKENS
            or self.max_num_active_reqs != _MAX_ACTIVE_REQUESTS
            or self.vllm_config.speculative_config
            or self.num_prefill_lookahead
            or self.need_mamba_block_aligned_split
            or self.lora_config
            or self.connector
            or self.ec_connector
            or self.cache_config.enable_prefix_caching
            or self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.data_parallel_size != 1
        ):
            raise ValueError("Unsupported topology, cache, or scheduling configuration for exclusive long prefill.")
        self._last_long_turn: dict[Request, int] = {}
        self._previous_was_long = False
        self._owner: Request | None = None
        self._ordinary: set[Request] | None = None
        self._waiting_readiness: dict[Request, bool] = {}

    def _isolation_enabled(self, request: Request) -> bool:
        return (
            request.num_prompt_tokens > self.horizon
            and not request.has_encoder_inputs
            and not request.use_structured_output
            and not request.resumable
            and request.pooling_params is None
        )

    def _is_long_prefill(self, request: Request) -> bool:
        return request.num_computed_tokens < request.num_prompt_tokens and self._isolation_enabled(request)

    def _waiting_candidates(self) -> list[Request]:
        free = max(0, self.max_num_active_reqs - len(self.running) - self.num_waiting_for_streaming_input)
        if not free or self.pause_state == PauseState.PAUSED_ALL:
            return []
        admissions = self.waiting if self.pause_state == PauseState.UNPAUSED else ()
        waiting = []
        for request in chain(self.kv_holding_waiting, admissions):
            # Native readiness may promote a grammar request or record its error.
            # Reuse the result in the native scan so those effects occur only once.
            ready = super()._handle_blocked_waiting_request(request)
            self._waiting_readiness[request] = ready
            if not ready or (request.num_stale_output_tokens and not request.drop_stale_output):
                continue
            waiting.append(request)
            if len(waiting) == free or self._is_long_prefill(request):
                break
        return waiting

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if request in self._waiting_readiness:
            return self._waiting_readiness[request]
        return super()._handle_blocked_waiting_request(request)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        try:
            return self._schedule_exclusive(throttle_prefills)
        finally:
            self._waiting_readiness.clear()
            self._owner = None
            self._ordinary = None

    def _schedule_exclusive(self, throttle_prefills: bool) -> SchedulerOutput:
        waiting = self._waiting_candidates()
        long_prefills = [r for r in self.running if self._is_long_prefill(r)]
        if waiting and self._is_long_prefill(waiting[0]):
            long_prefills.append(waiting[0])
        self._last_long_turn = {r: self._last_long_turn.get(r, self.current_step) for r in long_prefills}
        ordinary = [r for r in self.running if not self._is_long_prefill(r)]
        ordinary.extend(takewhile(lambda r: not self._is_long_prefill(r), waiting))
        # A new long can enter only at the first ready position. Leave queue
        # mutation and blocked-request skip/requeue ordering to the native scan.
        if long_prefills and (not ordinary or not self._previous_was_long):
            self._owner = min(long_prefills, key=self._last_long_turn.__getitem__)
        elif long_prefills or len(ordinary) < len(self.running) + len(waiting):
            self._ordinary = set(ordinary)
        owner = self._owner
        try:
            out = super().schedule(throttle_prefills=throttle_prefills)
            if owner is not None:
                # Rotate even after an unsuccessful attempt, so one blocked allocation cannot monopolize turns.
                self._last_long_turn[owner] = self.current_step
                if set(out.num_scheduled_tokens) - {owner.request_id}:
                    raise RuntimeError("Unexpected co-scheduling during an isolated long prefill.")
            return out
        finally:
            self._previous_was_long = owner is not None

    def _reserve_prefill_lookahead(self, request: Request, computed: int, budget: int) -> int:
        budget = super()._reserve_prefill_lookahead(request, computed, budget)
        if self._owner is not None:
            if request is not self._owner:
                return 0
            return min(
                budget,
                self.max_num_scheduled_tokens - computed % self.max_num_scheduled_tokens,
                request.num_prompt_tokens - computed,
            )
        if self._ordinary is not None and request not in self._ordinary:
            return 0
        # Upstream may skip an unready waiter and reach a new one beyond our bounded FCFS lookahead.
        if computed < request.num_prompt_tokens and self._isolation_enabled(request):
            return 0
        return budget
