# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Group Ling DSpark decode steps by target graph width on the PD consumer."""

from collections import deque

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request

from vllm_ascend.models.bailing_moe_v3 import DSPARK_GRAPH_QUERY_LEN, use_ling_dspark_dual_graph

# Real prompt chunks can have arbitrary lengths. Keep them separate from both
# graph widths, even when a chunk happens to have the same number of rows.
_PREFILL = 0
_ANCHOR_ONLY = 1


class LingDSparkAsyncScheduler(AsyncScheduler):
    """Keep each decode batch uniform without padding beyond the context window."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not self.scheduler_config.async_scheduling or not use_ling_dspark_dual_graph(self.vllm_config):
            raise ValueError("LingDSparkAsyncScheduler requires async scheduling and Ling DSpark dual graphs")
        self._step_width: int | None = None
        self._deferred_widths: deque[int] = deque()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # A long-running full-width request must not keep a short tail or a
        # newly arrived PD request waiting forever. Give each deferred group
        # one turn, keeping the order of requests within each group intact.
        self._step_width = self._deferred_widths.popleft() if self._deferred_widths else None
        output = super().schedule(throttle_prefills)
        if not output.total_num_scheduled_tokens:
            # An abort or async rejection can make a pending width disappear.
            # The next step must be free to schedule the first ready request.
            self._deferred_widths.clear()
        return output

    def _reserve_prefill_lookahead(self, request: Request, num_computed_tokens: int, num_new_tokens: int) -> int:
        # Both RUNNING and WAITING reach this hook after the window, token
        # budget, Mamba alignment and PD placeholder checks, before allocating
        # KV slots. Returning zero leaves the request and its drafts untouched.
        count = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        if not count:
            return 0

        # Pending async output is part of the real prefix. Only a single
        # remaining anchor over cached context can be a decode. This also
        # covers the last prompt token following a remote KV transfer.
        remaining = request.num_tokens + request.num_output_placeholders - num_computed_tokens
        width = _PREFILL
        if num_computed_tokens > 0 and remaining == _ANCHOR_ONLY:
            # Keep the full set of five drafts (including PD placeholders)
            # whenever it fits. With only 1..5 positions available, schedule
            # just the anchor. The parent then computes zero scheduled drafts
            # and advances the KV and async placeholder counts by exactly one.
            width = DSPARK_GRAPH_QUERY_LEN if count == DSPARK_GRAPH_QUERY_LEN else _ANCHOR_ONLY
            count = width

        if self._step_width is None:
            self._step_width = width
        if width != self._step_width:
            if width not in self._deferred_widths:
                self._deferred_widths.append(width)
            return 0
        return count
