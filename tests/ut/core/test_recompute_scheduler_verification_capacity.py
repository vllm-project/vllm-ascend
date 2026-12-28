# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import (
    create_dyntra_lb_scheduler,
    make_dyntra_test_config,
)
from tests.ut.kv_offload.utils import create_model_runner_output, create_request
from vllm_ascend.core.recompute_scheduler import RecomputeScheduler, RecomputeSchedulerConfig


PUBLIC_LIMIT = 128
VERIFICATION_CAPACITY = 134


def _make_scheduler(*, verification_capacity=VERIFICATION_CAPACITY):
    config = make_dyntra_test_config(max_num_seqs=4, max_num_batched_tokens=256, block_size=16)
    config.kv_transfer_config = None
    config.model_config.max_model_len = verification_capacity
    config.scheduler_config = RecomputeSchedulerConfig.initialize_from_config(config)
    config.scheduler_config.public_max_model_len = PUBLIC_LIMIT
    config.scheduler_config.decode_verification_capacity = verification_capacity
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=RecomputeScheduler)
    scheduler.num_spec_tokens = 3
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.dynamic_sd_lookup = None
    return scheduler


def _add_boundary_request(scheduler):
    # Simulate the first decode after prefill/remote KV: one sampled token is
    # already accepted and only one real output slot remains in public context.
    request = create_request(request_id=1, num_tokens=PUBLIC_LIMIT - 1, max_tokens=100, block_size=16)
    scheduler.add_request(request)
    request.num_computed_tokens = request.num_tokens - 1
    return request


def test_scheduler_keeps_public_stop_limit_separate_from_verification_capacity():
    scheduler = _make_scheduler()

    assert scheduler.max_model_len == PUBLIC_LIMIT
    assert scheduler.verification_capacity == VERIFICATION_CAPACITY
    assert scheduler.kv_cache_manager.max_model_len == VERIFICATION_CAPACITY


def test_boundary_decode_keeps_full_verification_width():
    scheduler = _make_scheduler()
    request = _add_boundary_request(scheduler)

    output = scheduler.schedule()

    # 126 computed + 4 verification rows + 1 sampled slot = 131, which exceeds
    # the public 128 limit but fits the internal 134 capacity.
    assert output.num_scheduled_tokens == {request.request_id: 4}
    assert output.scheduled_spec_decode_tokens == {request.request_id: [-1, -1, -1]}


def test_boundary_decode_is_not_padded_without_internal_capacity():
    scheduler = _make_scheduler(verification_capacity=PUBLIC_LIMIT)
    request = _add_boundary_request(scheduler)

    output = scheduler.schedule()

    assert scheduler.verification_capacity == PUBLIC_LIMIT
    assert output.num_scheduled_tokens == {request.request_id: 1}
    assert output.scheduled_spec_decode_tokens == {}


def test_accepted_verification_group_stops_at_public_limit():
    scheduler = _make_scheduler()
    request = _add_boundary_request(scheduler)
    output = scheduler.schedule()
    model_runner_output = create_model_runner_output([request])
    # All four verification rows are accepted; only one fits before the public
    # context limit and the rest must be trimmed.
    model_runner_output.sampled_token_ids = [[11, 12, 13, 14]]

    result = scheduler.update_from_output(output, model_runner_output)

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request.num_tokens == PUBLIC_LIMIT
    assert request.num_output_tokens == 1
    assert result[0].outputs[0].new_token_ids == [11]
    assert request.request_id not in scheduler.requests


def test_verification_capacity_field_does_not_change_public_stop():
    scheduler = _make_scheduler()
    # Public max_tokens can exceed the remaining context; the scheduler must
    # stop at PUBLIC_LIMIT rather than rely on rewriting request.max_tokens.
    request = _add_boundary_request(scheduler)
    assert request.max_tokens == 100

    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == 4
