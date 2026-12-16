# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Handle explicit MoE token-cut deferrals in scheduler output accounting."""

from __future__ import annotations

import os
from functools import wraps

from vllm_ascend.ascend_config import is_token_cut_mooncake_consumer
from vllm_ascend.worker.moe_token_cut_handoff import get_deferred_request_ids
from vllm_ascend.worker.moe_token_cut_scheduler import (
    apply_scheduler_rollbacks,
    prepare_scheduler_rollbacks,
    restore_scheduler_rollbacks,
)

_PATCH_MARKER = "_vllm_ascend_moe_token_cut_patched"


def _is_pd_token_cut(config) -> bool:
    return is_token_cut_mooncake_consumer(getattr(config, "kv_transfer_config", None)) and bool(
        (config.additional_config or {}).get("moe_token_cut_config", {}).get("enabled")
    )


def _schedule_pd_restore_round(scheduler, schedule, throttle_prefills):
    from vllm.v1.core.sched.interface import PauseState

    pause_state = scheduler.pause_state
    # PAUSED_NEW prevents admission while the connector still builds metadata
    # and reports completions for transfers already in flight.
    paused_new = pause_state == PauseState.UNPAUSED
    if paused_new:
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
    blocked = [
        (request, request.next_decode_eligible_step)
        for request in scheduler.running
        if request.num_computed_tokens < request.num_prompt_tokens
        or request.num_tokens - request.num_computed_tokens != 1
    ]
    for request, _ in blocked:
        request.next_decode_eligible_step = scheduler.current_step + 2
    try:
        output = schedule(scheduler, throttle_prefills)
    finally:
        for request, eligible_step in blocked:
            request.next_decode_eligible_step = eligible_step
        if paused_new:
            scheduler.set_pause_state(pause_state)
    output.moe_token_cut_allow_cut = False
    return output


def _patch_pd_token_cut_rounds():
    from vllm.config.parallel import ParallelConfig
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import DPEngineCoreProc

    current_schedule = Scheduler.schedule
    current_step = DPEngineCoreProc._process_engine_step
    current_add_request = DPEngineCoreProc.add_request
    if getattr(current_step, _PATCH_MARKER, False):
        return

    check_interval = max(1, int(os.environ.get("PD_TOKEN_CUT_CHECK_INTERVAL", "8")))

    @wraps(current_schedule)
    def schedule(self, throttle_prefills=False):
        if getattr(self, "_moe_token_cut_pd_restore_round", False):
            return _schedule_pd_restore_round(self, current_schedule, throttle_prefills)
        output = current_schedule(self, throttle_prefills)
        if output.num_scheduled_tokens and _is_pd_token_cut(self.vllm_config):
            if not getattr(self, "_moe_token_cut_step_allows_cut", True):
                output.moe_token_cut_allow_cut = False
                return output
            check_opt_in = not output.scheduled_new_reqs
            once = self.vllm_config.additional_config["moe_token_cut_config"].get("cut_once_per_request", False)
            if once or check_opt_in:
                for rid in output.num_scheduled_tokens:
                    request = self.requests[rid]
                    if (once and getattr(request, "_moe_token_cut_used", False)) or (
                        check_opt_in and not _request_allows_pd_cut(request)
                    ):
                        # The worker still participates if an EP peer needs communication.
                        output.moe_token_cut_allow_cut = False
                        break
        return output

    @wraps(current_step)
    def engine_step(self):
        # Idle DP ranks reach this hook before taking the existing dummy-forward
        # path even when they have no local SchedulerOutput.
        if not _is_pd_token_cut(self.vllm_config) or not (
            self.engines_running or self.scheduler.has_unfinished_requests()
        ):
            return current_step(self)

        scheduler = self.scheduler
        step = getattr(self, "_moe_token_cut_engine_step", 0)
        self._moe_token_cut_engine_step = step + 1
        restore_active = getattr(self, "_moe_token_cut_restore_active", False)
        step_allows_cut = (check_interval <= 1) or (step % check_interval == 0)
        # A cut can only occur on step % check_interval == 0. Therefore parked
        # rows can only exist right after a cut-eligible step ((step - 1) % check_interval == 0)
        # or while a multi-step restore cycle is already active. Skip the blocking
        # CPU Gloo all_reduce on all other steps (7/8 of steps when interval=8).
        need_gloo = (
            check_interval <= 1
            or restore_active
            or (step > 0 and ((step - 1) % check_interval == 0))
        )
        if need_gloo:
            restore_round = ParallelConfig.has_unfinished_dp(
                self.dp_group, bool(getattr(scheduler, "_moe_token_cut_parked_request_ids", ()))
            )
            self._moe_token_cut_restore_active = bool(restore_round)
            scheduler._moe_token_cut_pd_restore_round = restore_round
        else:
            scheduler._moe_token_cut_pd_restore_round = False
        scheduler._moe_token_cut_step_allows_cut = step_allows_cut
        # Once this rank joined the active wave, it must run a dummy forward
        # even if the final local request was cancelled during the step.
        self.engines_running = True
        try:
            return current_step(self)
        finally:
            scheduler._moe_token_cut_pd_restore_round = False
            scheduler._moe_token_cut_step_allows_cut = True

    @wraps(current_add_request)
    def add_request(self, request, request_wave=0):
        result = current_add_request(self, request, request_wave)
        if _is_pd_token_cut(self.vllm_config) and not self.ignore_start_dp_wave:
            # The coordinator wakes the peers, excluding the target rank.
            # The target still joins the wave if the request is aborted before
            # the first scheduling step.
            self.engines_running = True
        return result

    setattr(engine_step, _PATCH_MARKER, True)
    Scheduler.schedule = schedule
    DPEngineCoreProc._process_engine_step = engine_step
    DPEngineCoreProc.add_request = add_request


def _request_allows_pd_cut(request) -> bool:
    params = request.sampling_params
    return params is not None and (params.extra_args or {}).get("moe_token_cut") == 1


def update_parked_request_ids(
    parked_request_ids: set[str],
    scheduled_request_ids: set[str],
    deferred_request_ids: set[str],
) -> set[str]:
    """Advance KV-pin ownership after one successful Scheduler update."""
    parked = set(parked_request_ids)
    parked.difference_update(scheduled_request_ids - deferred_request_ids)
    parked.update(deferred_request_ids)
    return parked


def _patch_scheduler_update_from_output() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    current_update_from_output = Scheduler.update_from_output
    if getattr(current_update_from_output, _PATCH_MARKER, False):
        return

    @wraps(current_update_from_output)
    def _patched_update_from_output(self, scheduler_output, model_runner_output):
        deferred_ids = get_deferred_request_ids(model_runner_output)
        pd_token_cut = _is_pd_token_cut(getattr(self, "vllm_config", None))
        if deferred_ids and pd_token_cut:
            # EngineCore applies queued aborts before handing back model output.
            deferred_ids = tuple(
                rid for rid in deferred_ids
                if (request := self.requests.get(rid)) is not None and not request.is_finished()
            )
        deferred = set(deferred_ids)
        scheduled = set(scheduler_output.num_scheduled_tokens)
        rollbacks = prepare_scheduler_rollbacks(
            self,
            scheduler_output,
            model_runner_output,
            deferred_request_ids=deferred_ids,
        )
        apply_scheduler_rollbacks(rollbacks)
        try:
            # Upstream still sees every scheduled row, so it retires
            # num_in_flight_tokens. Empty sampled-token rows emit no output.
            result = current_update_from_output(
                self,
                scheduler_output,
                model_runner_output,
            )
        except Exception:
            # Undo only the mutation owned by this wrapper. The caller retains
            # the original exception and can handle any upstream mutations.
            restore_scheduler_rollbacks(rollbacks)
            raise
        parked = getattr(self, "_moe_token_cut_parked_request_ids", set())
        if pd_token_cut:
            # KV error handling can finish a request during the upstream update.
            deferred = {rid for rid in deferred if rid in self.requests and not self.requests[rid].is_finished()}
            if deferred and self.vllm_config.additional_config["moe_token_cut_config"].get("cut_once_per_request"):
                # Charge the committed cut once, even if a restore or preemption follows.
                for rid in deferred:
                    self.requests[rid]._moe_token_cut_used = True
        self._moe_token_cut_parked_request_ids = update_parked_request_ids(parked, scheduled, deferred)
        return result

    setattr(_patched_update_from_output, _PATCH_MARKER, True)
    Scheduler.update_from_output = _patched_update_from_output

    current_free_blocks = Scheduler._free_request_blocks

    @wraps(current_free_blocks)
    def _patched_free_request_blocks(self, request):
        parked = getattr(self, "_moe_token_cut_parked_request_ids", ())
        if request.request_id in parked and not request.is_finished():
            raise RuntimeError("cannot free KV blocks owned by a parked MoE token-cut request")
        result = current_free_blocks(self, request)
        if request.is_finished():
            getattr(self, "_moe_token_cut_parked_request_ids", set()).discard(request.request_id)
        return result

    Scheduler._free_request_blocks = _patched_free_request_blocks

    current_preempt = Scheduler._preempt_request

    @wraps(current_preempt)
    def _patched_preempt_request(self, request, *args, **kwargs):
        parked = getattr(self, "_moe_token_cut_parked_request_ids", ())
        if request.request_id in parked:
            if _is_pd_token_cut(getattr(self, "vllm_config", None)):
                # A preemption starts a fresh computation. The Worker consumes
                # preempted_req_ids before using any cached checkpoint.
                parked.remove(request.request_id)
                try:
                    return current_preempt(self, request, *args, **kwargs)
                except Exception:
                    parked.add(request.request_id)
                    raise
            raise RuntimeError(
                "cannot preempt a MoE token-cut request before its saved "
                "cross-layer state is restored"
            )
        return current_preempt(self, request, *args, **kwargs)

    Scheduler._preempt_request = _patched_preempt_request


def _install_pd_prompt_tail_proof(scheduler_cls):
    from vllm.v1.request import RequestStatus

    promote = scheduler_cls._update_waiting_for_remote_kv
    if getattr(promote, "_pd_prompt_tail_proof", False):
        return
    schedule = scheduler_cls.schedule

    @wraps(promote)
    def update_waiting_for_remote_kv(self, request):
        # Check the original worker signals before upstream consumes them and
        # reduces a full prompt hit by one token to sample the first output.
        prompt_tokens = request.num_prompt_tokens
        # This proof describes KV readiness. The worker agreement decides whether
        # the entire group can run an identity replay on this step.
        full_hit = (
            _is_pd_token_cut(self.vllm_config)
            and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id in self.finished_recving_kv_req_ids
            and request.request_id not in self.failed_recving_kv_req_ids
            and not (request.kv_transfer_params or {}).get("do_virtual")
            and request.num_preemptions == 0
            and request.num_output_tokens == 0
            and prompt_tokens > 1
            and request.num_computed_tokens == request.num_tokens == prompt_tokens
        )
        request._pd_identity_kv_ready_prompt_tokens = None
        result = promote(self, request)
        if full_hit and request.num_computed_tokens == prompt_tokens - 1:
            # Admission may occur in a later step. Ownership follows the
            # Request object, including if an ID is cancelled and reused.
            request._pd_identity_kv_ready_prompt_tokens = prompt_tokens
        return result

    @wraps(schedule)
    def schedule_prompt_tail(self, *args, **kwargs):
        output = schedule(self, *args, **kwargs)
        ready = []
        for new in output.scheduled_new_reqs:
            request = self.requests.get(new.req_id)
            prompt_tokens = getattr(request, "_pd_identity_kv_ready_prompt_tokens", None)
            if prompt_tokens is None:
                continue
            del request._pd_identity_kv_ready_prompt_tokens
            if (
                request.num_preemptions == 0
                and request.num_output_tokens == 0
                and request.num_prompt_tokens == prompt_tokens
                and new.num_computed_tokens == prompt_tokens - 1
                and output.num_scheduled_tokens.get(new.req_id) == 1
            ):
                ready.append(new.req_id)
        if ready:
            output._pd_identity_kv_ready_ids = tuple(ready)
        return output

    update_waiting_for_remote_kv._pd_prompt_tail_proof = True
    scheduler_cls._update_waiting_for_remote_kv = update_waiting_for_remote_kv
    scheduler_cls.schedule = schedule_prompt_tail


_patch_scheduler_update_from_output()
_patch_pd_token_cut_rounds()

if os.environ.get("ASCEND_PD_REPLAY_PROMPT_TAIL") == "1":
    from vllm.v1.core.sched.scheduler import Scheduler

    _install_pd_prompt_tail_proof(Scheduler)

if os.environ.get("ASCEND_PD_TRACE_DECODE_34") == "1":
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_ascend.pd_decode_trace import install_scheduler_trace

    install_scheduler_trace(Scheduler)