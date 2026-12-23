# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request


_PREFILL_CHUNK_HOOK = (
    "_clip_prefill_chunk_end" if hasattr(Scheduler, "_clip_prefill_chunk_end") else "_reserve_prefill_lookahead"
)


class DeepseekV41CacheOnlyScheduler(Scheduler):
    """Complete dedicated producer requests after the last prefill chunk."""

    def _clip_prefill_chunk_end(self, request: Request, num_computed_tokens: int, num_new_tokens: int) -> int:
        clip_chunk = getattr(super(), _PREFILL_CHUNK_HOOK)
        num_new_tokens = clip_chunk(request, num_computed_tokens, num_new_tokens)
        # Core counts scheduled tokens before their KV is ready. Wait for older
        # chunks before scheduling the last one so only its output can finish P.
        if request.num_in_flight_tokens and num_computed_tokens + num_new_tokens >= request.num_prompt_tokens:
            return 0
        return num_new_tokens

    # vLLM releases with the previous hook enter the same cache-only path.
    _reserve_prefill_lookahead = _clip_prefill_chunk_end

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        if any(model_runner_output.sampled_token_ids):
            raise RuntimeError("A DeepSeek V4.1 cache-only producer returned sampled tokens.")

        # The Core consumes runner output after the KV-ready event. Reuse its
        # prompt-completion path and keep the flag scoped to this scheduler step.
        was_encoder_only = self.is_mm_encoder_only
        self.is_mm_encoder_only = True
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self.is_mm_encoder_only = was_encoder_only


class DeepseekV41DecodeReplayScheduler(AsyncScheduler):
    """Align Decode replay with the prefill steps coordinated across DP ranks."""

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if throttle_prefills:
            # During Decode, a saturated rank waits for the shared prefill step.
            # Otherwise its mixed replay step interrupts Decode graphs on its peers.
            self.prefill_capacity_bound = False
        return super().schedule(throttle_prefills)
