#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Opt-in whole-request prefill packing and balanced chunk splitting scheduler.

Select via ``additional_config.scheduler_config.prefill_packing_config``
(``enabled: true``) or explicitly via ``--scheduler-cls`` with
``PrefillPackingScheduler`` / ``PrefillPackingAsyncScheduler``.

This thin wrapper delegates scheduling to upstream ``Scheduler`` /
``AsyncScheduler`` without copying the upstream scheduling loop: before
``super().schedule()``, it optionally reorders the head of ``self.waiting``
for bounded lookahead packing and temporarily narrows
``self.max_num_scheduled_tokens`` (always restored in ``finally``) to avoid
ragged tail splits.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from typing import TYPE_CHECKING

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler as _SchedulerBase

    from vllm_ascend.ascend_config import PrefillPackingConfig
else:
    _SchedulerBase = object

_PREFILL_PACKING_CLASS_NAMES = frozenset(
    {
        "PrefillPackingScheduler",
        "PrefillPackingAsyncScheduler",
    }
)


def is_prefill_packing_scheduler(scheduler_cls: str | type[object] | None) -> bool:
    """Return whether ``scheduler_cls`` refers to a prefill packing scheduler."""
    if scheduler_cls is None:
        return False
    name = scheduler_cls.__name__ if isinstance(scheduler_cls, type) else scheduler_cls.rsplit(".", 1)[-1]
    return name in _PREFILL_PACKING_CLASS_NAMES


def balanced_chunk_size(num_tokens: int, budget: int, min_budget: int) -> int:
    """Split a ``> budget`` prefill evenly so every chunk stays in ``[budget / 2, budget]``.

    Returns ``num_tokens`` unchanged when balanced splitting is disabled
    (``min_budget <= 0``), when ``budget < min_budget``, or when
    ``num_tokens <= budget``.
    """
    if min_budget <= 0 or budget < min_budget or num_tokens <= budget:
        return num_tokens
    num_chunks = (num_tokens + budget - 1) // budget
    return (num_tokens + num_chunks - 1) // num_chunks


class PrefillPackingMixin(_SchedulerBase):
    """Thin scheduler wrapper for whole-request prefill packing and balanced chunking."""

    max_num_scheduled_tokens: int
    _prefill_packing_config: PrefillPackingConfig
    _prefill_pack_skips: dict[str, int]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from vllm_ascend.ascend_config import PrefillPackingConfig, init_ascend_config

        cfg = init_ascend_config(self.vllm_config).scheduler_config.prefill_packing_config
        # Support standalone --scheduler-cls usage even when enabled=False in additional_config.
        if not cfg.enabled:
            cfg = PrefillPackingConfig(
                enabled=True,
                whole_request_packing=cfg.whole_request_packing,
                lookahead_window=cfg.lookahead_window,
                max_skips=cfg.max_skips,
                balanced_chunk_min_budget=cfg.balanced_chunk_min_budget,
            )
        self._prefill_packing_config = cfg
        self._prefill_pack_skips = {}

    def _effective_long_threshold(self) -> int:
        helper = getattr(self, "_effective_long_prefill_threshold", None)
        if callable(helper):
            get_counts = getattr(self, "get_request_counts", None)
            if callable(get_counts):
                num_running, num_waiting = get_counts()
            else:
                num_running, num_waiting = len(self.running), len(self.waiting)
            return int(helper(num_running + num_waiting))
        return int(getattr(self.scheduler_config, "long_prefill_token_threshold", 0) or 0)

    def _estimate_running_tokens(self, request: Request, long_prefill_threshold: int) -> tuple[int, bool]:
        """Return ``(estimated_tokens, is_prefill)`` for an active running request."""
        needs_no_more = getattr(self, "_needs_no_more_steps", None)
        if callable(needs_no_more) and needs_no_more(request):
            return 0, False
        # Upstream Scheduler.schedule() increments self.current_step at entry before
        # checking next_decode_eligible_step, so plan against current_step + 1.
        next_step = getattr(self, "current_step", 0) + 1
        if next_step < getattr(request, "next_decode_eligible_step", 0):
            return 0, False

        num_tokens_with_spec = getattr(request, "num_tokens_with_spec", request.num_tokens)
        num_placeholders = getattr(request, "num_output_placeholders", 0)
        need = num_tokens_with_spec + num_placeholders - request.num_computed_tokens
        if need <= 0:
            return 0, False
        if 0 < long_prefill_threshold < need:
            need = long_prefill_threshold
        max_model_len = getattr(self, "max_model_len", None)
        if isinstance(max_model_len, int) and max_model_len > 0:
            sampled = getattr(self, "num_sampled_tokens_per_step", 1)
            need = min(need, max(0, max_model_len - request.num_computed_tokens - sampled))
            if need <= 0:
                return 0, False
        is_prefill = request.num_computed_tokens < request.num_prompt_tokens
        return need, is_prefill

    def _estimate_waiting_tokens(self, request: Request, long_prefill_threshold: int) -> int:
        """Estimate uncached tokens required to complete ``request``'s prefill."""
        if request.num_computed_tokens > 0:
            computed = request.num_computed_tokens
        else:
            kv_manager = getattr(self, "kv_cache_manager", None)
            probe = getattr(kv_manager, "get_num_cached_tokens", None)
            computed = int(probe(request)) if callable(probe) else 0
        need = max(1, request.num_tokens - computed)
        if 0 < long_prefill_threshold < need:
            need = long_prefill_threshold
        return need

    def _plan_step(
        self, limit: int, throttle_prefills: bool
    ) -> tuple[int, list[Request] | None, list[Request] | None, dict[str, list[str]]]:
        """Compute step budget cap and optional bounded-lookahead waiting reorder."""
        cfg = self._prefill_packing_config
        if getattr(self, "is_mm_encoder_only", False):
            return limit, None, None, {}
        if getattr(self, "_pause_state", PauseState.UNPAUSED) != PauseState.UNPAUSED:
            return limit, None, None, {}

        long_prefill_threshold = self._effective_long_threshold()

        active_running: list[tuple[int, bool]] = []
        running_tokens = 0
        running_has_prefill = False
        for req in self.running:
            need, is_prefill = self._estimate_running_tokens(req, long_prefill_threshold)
            if need <= 0:
                continue
            active_running.append((need, is_prefill))
            running_tokens += need
            if is_prefill:
                running_has_prefill = True

        # Single active running prefill continuing a >budget prompt: apply balanced split.
        if (
            len(active_running) == 1
            and active_running[0][1]
            and active_running[0][0] > limit
            and cfg.balanced_chunk_min_budget > 0
        ):
            balanced = balanced_chunk_size(active_running[0][0], limit, cfg.balanced_chunk_min_budget)
            return min(balanced, limit), None, None, {}

        if running_tokens >= limit:
            return limit, None, None, {}

        # Avoid interfering when async KV load queues or throttled decode-only prefills are active.
        if getattr(self, "kv_holding_waiting", None) or getattr(self, "async_kv_waiting", None):
            return limit, None, None, {}
        hold = getattr(self, "prefill_hold", None)
        defer_prefills = (
            hold.hold if hold is not None else throttle_prefills and not getattr(self, "prefill_capacity_bound", False)
        ) and any(not is_p for _, is_p in active_running)
        if defer_prefills:
            return limit, None, None, {}
        if not self.waiting:
            return limit, None, None, {}

        max_active_reqs = getattr(self, "max_num_active_reqs", self.max_num_running_reqs)
        num_active_reqs = len(self.running) + getattr(self, "num_waiting_for_streaming_input", 0)
        remaining_slots = max_active_reqs - num_active_reqs
        if remaining_slots <= 0:
            return limit, None, None, {}

        remaining_budget = limit - running_tokens
        planned_tokens = running_tokens
        step_has_prefill = running_has_prefill

        admitted: list[Request] = []
        committed_skipped: list[Request] = []
        tentative_skipped: list[Request] = []
        promoted_after: dict[str, list[str]] = {}
        lookahead_used = 0
        last_admitted_pos = -1
        held_back_waiting = False

        max_scan = min(len(self.waiting), remaining_slots + cfg.lookahead_window + 1)
        head = list(itertools.islice(self.waiting, max_scan))

        for pos, req in enumerate(head):
            if remaining_budget <= 0 or remaining_slots <= 0:
                break

            need = self._estimate_waiting_tokens(req, long_prefill_threshold)

            if need <= remaining_budget:
                admitted.append(req)
                planned_tokens += need
                remaining_budget -= need
                remaining_slots -= 1
                if need > 1:
                    step_has_prefill = True
                if tentative_skipped:
                    committed_skipped.extend(tentative_skipped)
                    tentative_skipped = []
                for skipped_req in committed_skipped:
                    promoted_after.setdefault(skipped_req.request_id, []).append(req.request_id)
                last_admitted_pos = pos
                continue

            # Request does not fit whole in remaining_budget.
            if planned_tokens == 0:
                # Starting alone with >budget prompt: apply balanced chunk splitting.
                balanced = balanced_chunk_size(need, limit, cfg.balanced_chunk_min_budget)
                return min(balanced, limit), None, None, {}

            if not cfg.whole_request_packing:
                return limit, None, None, {}

            # Decode-only step + >limit prompt: allow admission so long prompts are not starved.
            if not step_has_prefill and need > limit:
                balanced = balanced_chunk_size(need, remaining_budget, cfg.balanced_chunk_min_budget)
                return min(planned_tokens + balanced, limit), None, None, {}

            # Bounded lookahead with aging on plain waiting requests.
            can_skip = (
                req.status == RequestStatus.WAITING
                and req.num_computed_tokens == 0
                and lookahead_used < cfg.lookahead_window
                and self._prefill_pack_skips.get(req.request_id, 0) < cfg.max_skips
                and pos + 1 < len(head)
            )
            if can_skip:
                tentative_skipped.append(req)
                lookahead_used += 1
                continue

            held_back_waiting = True
            break

        # Cap step budget at planned_tokens only when an unfit waiting request remains held back.
        should_cap = held_back_waiting or bool(tentative_skipped) or bool(committed_skipped)
        step_budget = planned_tokens if should_cap and planned_tokens > 0 else limit

        if committed_skipped and last_admitted_pos >= 0:
            original_window = head[: last_admitted_pos + 1]
            reordered_window = admitted + committed_skipped
            return step_budget, original_window, reordered_window, promoted_after

        return step_budget, None, None, {}

    def _apply_waiting_order(self, original_window: list[Request], reordered_window: list[Request]) -> None:
        self.waiting.remove_requests(original_window)
        for req in reversed(reordered_window):
            self.waiting.prepend_request(req)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        limit = self.max_num_scheduled_tokens
        step_budget, original_window, reordered_window, promoted_after = self._plan_step(limit, throttle_prefills)

        reordered = original_window is not None and reordered_window is not None
        if reordered:
            self._apply_waiting_order(original_window, reordered_window)

        self.max_num_scheduled_tokens = step_budget
        try:
            output = super().schedule(throttle_prefills)
        except Exception:
            if reordered:
                # Restore original FCFS order if scheduling aborted before mutating the queue.
                current_head = list(itertools.islice(self.waiting, len(reordered_window)))
                if current_head == reordered_window:
                    self._apply_waiting_order(reordered_window, original_window)
            raise
        finally:
            self.max_num_scheduled_tokens = limit

        admitted_ids = {req.req_id for req in output.scheduled_new_reqs}
        for skipped_id, jumpers in promoted_after.items():
            if any(jumper in admitted_ids for jumper in jumpers):
                self._prefill_pack_skips[skipped_id] = self._prefill_pack_skips.get(skipped_id, 0) + 1

        # Clean up tracking for admitted and finished requests.
        for req_id in admitted_ids:
            self._prefill_pack_skips.pop(req_id, None)
        for req_id in output.finished_req_ids:
            self._prefill_pack_skips.pop(req_id, None)

        return output

    def finish_requests(
        self,
        request_ids: str | Iterable[str] | None,
        finished_status: RequestStatus,
    ) -> list[Request]:
        if request_ids is None or isinstance(request_ids, str):
            finished = super().finish_requests(request_ids, finished_status)
            if request_ids is None:
                self._prefill_pack_skips.clear()
            else:
                self._prefill_pack_skips.pop(request_ids, None)
            return finished

        req_id_list = list(request_ids)
        finished = super().finish_requests(req_id_list, finished_status)
        for req_id in req_id_list:
            self._prefill_pack_skips.pop(req_id, None)
        return finished


class PrefillPackingScheduler(PrefillPackingMixin, Scheduler):
    """Synchronous scheduler with opt-in whole-request prefill packing and balanced chunking."""


class PrefillPackingAsyncScheduler(PrefillPackingMixin, AsyncScheduler):
    """Asynchronous scheduler with opt-in whole-request prefill packing and balanced chunking."""
