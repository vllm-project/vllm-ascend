# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from vllm_ascend.core.pipeline_prefill_scheduler import PipelinePrefillAsyncScheduler


@pytest.fixture
def scheduler():
    scheduler = object.__new__(PipelinePrefillAsyncScheduler)
    scheduler.max_num_scheduled_tokens = 16384
    scheduler.running = [SimpleNamespace(num_prompt_tokens=32768, num_computed_tokens=32768)]
    scheduler.waiting = []
    return scheduler


@pytest.mark.parametrize(
    "running,waiting,budget",
    [(0, 0, 16384), (0, 4096, 4096), (4097, 0, 8192), (4096, 8193, 12288), (131072, 4096, 16384)],
)
def test_prefill_budget(scheduler, running, waiting, budget):
    if running:
        scheduler.running.append(SimpleNamespace(num_prompt_tokens=running, num_computed_tokens=1))
    if waiting:
        scheduler.waiting = SimpleNamespace(peek_request=lambda: SimpleNamespace(num_prompt_tokens=waiting))

    with patch.object(AsyncScheduler, "schedule", autospec=True) as schedule:
        schedule.side_effect = lambda current, throttle: (current.max_num_scheduled_tokens, throttle)
        assert scheduler.schedule(throttle_prefills=True) == (budget, True)
    assert scheduler.max_num_scheduled_tokens == 16384


def test_restore_after_failed_schedule(scheduler):
    scheduler.waiting = SimpleNamespace(peek_request=lambda: SimpleNamespace(num_prompt_tokens=1))

    def fail(current, throttle):
        assert current.max_num_scheduled_tokens == 4096
        raise RuntimeError("schedule failed")

    with patch.object(AsyncScheduler, "schedule", fail), pytest.raises(RuntimeError, match="schedule failed"):
        scheduler.schedule()
    assert scheduler.max_num_scheduled_tokens == 16384
