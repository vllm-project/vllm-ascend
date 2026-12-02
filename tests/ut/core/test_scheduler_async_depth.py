# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.kv_offload.utils import create_model_runner_output, create_request
from vllm_ascend.core.dyntra_lb_scheduler import AsyncDyntraLBScheduler, DyntraLBScheduler
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeScheduler,
)
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="Configurable async depth requires vLLM main")

ASYNC_SCHEDULERS = [AsyncDyntraLBScheduler, AsyncRecomputeScheduler, AsyncDyntraLBRecomputeScheduler]
SCHEDULERS = [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler, DyntraLBRecomputeScheduler, *ASYNC_SCHEDULERS]


def _make_scheduler(scheduler_cls):
    config = make_dyntra_test_config()
    config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = issubclass(scheduler_cls, AsyncScheduler)
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls)
    if isinstance(scheduler, BalanceScheduler):
        scheduler._balance_enabled = True
        scheduler.balance_queue = [torch.tensor([0], dtype=torch.int)]
    return scheduler


@pytest.mark.parametrize("scheduler_cls", SCHEDULERS)
@pytest.mark.parametrize("pending_steps", [1, 2, 4])
def test_pending_output_at_max_tokens_does_not_schedule_more(scheduler_cls, pending_steps):
    scheduler = _make_scheduler(scheduler_cls)
    request = create_request(1, max_tokens=pending_steps)
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert request.request_id in first.num_scheduled_tokens

    # Every pending step guarantees one output token. Reproduce the state of
    # the running loop before any of those outputs has returned.
    request.num_computed_tokens = request.num_prompt_tokens + pending_steps - 1
    request.num_output_placeholders = pending_steps
    request.num_output_placeholder_steps = pending_steps
    request.num_in_flight_tokens = request.num_computed_tokens
    computed_before = request.num_computed_tokens

    output = scheduler.schedule()

    assert request.request_id not in output.num_scheduled_tokens
    assert request.num_computed_tokens == computed_before
    assert request.num_output_placeholders == pending_steps
    assert request.status == RequestStatus.RUNNING


@pytest.mark.parametrize("scheduler_cls", ASYNC_SCHEDULERS)
@pytest.mark.parametrize("max_tokens", [1, 2, 4])
def test_async_depth_stops_at_cap_and_drains_pending_outputs(scheduler_cls, max_tokens):
    scheduler = _make_scheduler(scheduler_cls)
    request = create_request(1, max_tokens=max_tokens)
    scheduler.add_request(request)
    pending = []
    for _ in range(max_tokens):
        output = scheduler.schedule()
        assert request.request_id in output.num_scheduled_tokens
        pending.append(output)

    assert request.num_output_placeholder_steps == max_tokens
    assert request.num_output_placeholders == max_tokens
    assert scheduler.schedule().num_scheduled_tokens == {}

    for output in pending:
        scheduler.update_from_output(output, create_model_runner_output([request]))

    assert request.num_output_tokens == max_tokens
    assert request.num_output_placeholders == 0
    assert request.num_output_placeholder_steps == 0
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
