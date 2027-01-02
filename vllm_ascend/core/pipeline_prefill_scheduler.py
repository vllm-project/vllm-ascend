# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.utils.math_utils import round_up
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput


class PipelinePrefillAsyncScheduler(AsyncScheduler):
    """Keep short prompts in separate pipeline microbatches on a dedicated prefill worker."""

    max_num_scheduled_tokens: int

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        limit = self.max_num_scheduled_tokens
        longest = max(
            (r.num_prompt_tokens for r in self.running if r.num_computed_tokens < r.num_prompt_tokens), default=0
        )
        if self.waiting:
            longest = max(longest, self.waiting.peek_request().num_prompt_tokens)
        if longest:
            # Retain at least a 4K tile for the projection kernels when the budget permits.
            self.max_num_scheduled_tokens = min(limit, round_up(longest, 4096))
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = limit
