# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState

from vllm_ascend.core.exclusive_scheduler import ExclusiveLongPrefillAsyncScheduler


@dataclass(eq=False)
class SchedulingRequest:
    request_id: str
    num_prompt_tokens: int
    num_computed_tokens: int = 0
    has_encoder_inputs: bool = False
    use_structured_output: bool = False
    resumable: bool = False
    pooling_params: object | None = None


def make_scheduler(running):
    scheduler = object.__new__(ExclusiveLongPrefillAsyncScheduler)
    scheduler.horizon = 2048
    scheduler.max_num_active_reqs = 4
    scheduler.max_num_scheduled_tokens = 64
    scheduler.running = running
    scheduler.waiting = []
    scheduler.kv_holding_waiting = []
    scheduler.num_waiting_for_streaming_input = 0
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler.current_step = 0
    scheduler._last_long_turn = {}
    scheduler._previous_was_long = False
    scheduler._owner = None
    scheduler._ordinary = None
    return scheduler


def test_long_prefill_turns_alternate_with_decode():
    first = SchedulingRequest("first", 4096)
    second = SchedulingRequest("second", 4096)
    decoding = SchedulingRequest("decoding", 32, 32)
    scheduler = make_scheduler([first, second, decoding])

    def dispatch(self, throttle_prefills=False):
        self.current_step += 1
        scheduled = {}
        for request in self.running:
            wanted = 1 if request is decoding else 64
            granted = self._reserve_prefill_lookahead(request, request.num_computed_tokens, wanted)
            if granted:
                scheduled[request.request_id] = granted
        return SimpleNamespace(num_scheduled_tokens=scheduled)

    with (
        patch.object(AsyncScheduler, "schedule", dispatch),
        patch.object(AsyncScheduler, "_reserve_prefill_lookahead", side_effect=lambda request, done, count: count),
    ):
        assert [scheduler.schedule().num_scheduled_tokens for _ in range(4)] == [
            {"first": 64},
            {"decoding": 1},
            {"second": 64},
            {"decoding": 1},
        ]


@pytest.mark.parametrize("constraint", ["use_structured_output", "resumable", "has_encoder_inputs"])
def test_constrained_requests_keep_native_allocation(constraint):
    request = SchedulingRequest("constrained", 4096)
    setattr(request, constraint, True)
    scheduler = make_scheduler([request])
    with patch.object(AsyncScheduler, "_reserve_prefill_lookahead", return_value=51) as reserve:
        assert scheduler._reserve_prefill_lookahead(request, 32, 64) == 51
        reserve.assert_called_once_with(request, 32, 64)


def test_reserved_chunk_stays_inside_prompt_boundary():
    request = SchedulingRequest("long", 4097, 4096)
    scheduler = make_scheduler([request])
    with (
        patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError("failed dispatch")),
        pytest.raises(RuntimeError, match="failed dispatch"),
    ):
        scheduler.schedule()
    assert scheduler._owner is None and scheduler._ordinary is None
    scheduler._owner = request
    with patch.object(AsyncScheduler, "_reserve_prefill_lookahead", return_value=64):
        assert scheduler._reserve_prefill_lookahead(request, 4096, 64) == 1
