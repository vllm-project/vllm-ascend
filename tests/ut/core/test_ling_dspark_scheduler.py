# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler
from tests.ut.kv_offload.utils import create_model_runner_output, create_request, create_vllm_config
from vllm_ascend.core.ling_dspark_scheduler import LingDSparkAsyncScheduler

_GRAPH_GATE = "vllm_ascend.core.ling_dspark_scheduler.use_ling_dspark_dual_graph"
_BLOCK_SIZE = 16
_WINDOW = 48


def _config():
    config = create_vllm_config(block_size=_BLOCK_SIZE, max_num_batched_tokens=512)
    config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = True
    return config


@pytest.fixture
def scheduler():
    # Exercise the upstream schedule and async placeholder updates with a
    # small CPU KV cache, without instantiating the Ling or DSpark models.
    with patch(_GRAPH_GATE, return_value=True):
        scheduler = create_dyntra_lb_scheduler(_config(), scheduler_cls=LingDSparkAsyncScheduler)
    scheduler.use_v2_model_runner = True
    scheduler.num_spec_tokens = 5
    scheduler.num_lookahead_tokens = 5
    scheduler.max_model_len = _WINDOW
    return scheduler


def _add(scheduler, request_id, prompt_len):
    request = create_request(request_id, num_tokens=prompt_len, block_size=_BLOCK_SIZE)
    scheduler.add_request(request)
    return request


def test_reject_unrelated_model():
    with pytest.raises(ValueError, match="dual graphs"):
        create_dyntra_lb_scheduler(_config(), scheduler_cls=LingDSparkAsyncScheduler)


@pytest.mark.parametrize("available", range(1, 7))
def test_window_tail_advances_only_scheduled_rows(scheduler, available):
    prompt = _WINDOW - 1 - available  # Leave room for the bonus token.
    request = _add(scheduler, 1, prompt)
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {request.request_id: prompt}
    assert request.num_output_placeholders == 1

    output = scheduler.schedule()
    width = 6 if available == 6 else 1
    assert output.num_scheduled_tokens == {request.request_id: width}
    assert output.scheduled_spec_decode_tokens == ({request.request_id: [-1] * 5} if width == 6 else {})
    assert request.num_computed_tokens == prompt + width
    assert request.num_in_flight_tokens == prompt + width
    assert request.num_output_placeholders == 1 + width
    assert request.num_computed_tokens < _WINDOW


@pytest.mark.parametrize("short_first", [False, True])
def test_mixed_batch_alternates_without_mutating_deferred_rows(scheduler, short_first):
    prompts = [8, _WINDOW - 4] * 8
    if short_first:
        prompts.reverse()
    requests = [_add(scheduler, i, prompt) for i, prompt in enumerate(prompts, 1)]
    scheduler.schedule()
    first, second = requests[::2], requests[1::2]
    first_width, second_width = (1, 6) if short_first else (6, 1)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {req.request_id: first_width for req in first}
    for req in second:
        assert req.num_output_placeholders == 1
        assert req.num_computed_tokens == req.num_prompt_tokens
        assert req.spec_token_ids == [-1] * 5
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {req.request_id: second_width for req in second}
    assert output.total_num_scheduled_tokens == 8 * second_width


@pytest.mark.parametrize("prompt, width", [(40, 6), (_WINDOW - 2, 1)])
def test_remote_kv_transfer_preserves_whole_placeholder_group(scheduler, prompt, width):
    connector = MagicMock()
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (prompt - 1, True)
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    scheduler.connector = connector
    request = _add(scheduler, 1, prompt)
    loading = scheduler.schedule()
    assert loading.total_num_scheduled_tokens == 0
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.finished_recving_kv_req_ids.add(request.request_id)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: width}
    assert output.scheduled_spec_decode_tokens == ({request.request_id: [-1] * 5} if width == 6 else {})
    assert request.num_output_placeholders == width
    assert request.num_computed_tokens == prompt - 1 + width


def test_waiting_pd_tail_can_join_or_defer_without_losing_loaded_kv(scheduler):
    regular = _add(scheduler, 1, 8)
    scheduler.schedule()
    connector = MagicMock()
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.side_effect = lambda req, _: (req.num_tokens - 1, True)
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    scheduler.connector = connector
    new = _add(scheduler, 2, 30)
    tail = _add(scheduler, 3, _WINDOW - 2)
    assert scheduler.schedule().num_scheduled_tokens == {regular.request_id: 6}
    scheduler.finished_recving_kv_req_ids.update((new.request_id, tail.request_id))
    full = scheduler.schedule()
    assert full.num_scheduled_tokens == {regular.request_id: 6, new.request_id: 6}
    assert full.scheduled_spec_decode_tokens[new.request_id] == [-1] * 5
    assert tail in scheduler.kv_holding_waiting
    assert tail.num_computed_tokens == tail.num_prompt_tokens - 1
    assert tail.num_output_placeholders == 0
    short = scheduler.schedule()
    assert short.num_scheduled_tokens == {tail.request_id: 1}
    assert not short.scheduled_spec_decode_tokens
    assert connector.get_num_new_matched_tokens.call_count == 2


def test_rejections_restore_full_width(scheduler):
    request = _add(scheduler, 1, _WINDOW - 10)
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, create_model_runner_output([request]))
    full = scheduler.schedule()
    assert full.total_num_scheduled_tokens == 6
    short = scheduler.schedule()
    assert short.total_num_scheduled_tokens == 1
    # All five drafts were rejected. The next step can once again verify
    # all six rows even with the intervening q=1 step still in flight.
    scheduler.update_from_output(full, create_model_runner_output([request]))
    assert request.num_computed_tokens == _WINDOW - 8
    assert request.num_output_placeholders == 1
    assert scheduler.schedule().total_num_scheduled_tokens == 6


def test_deferred_request_abort_cannot_stall_the_batch(scheduler):
    regular = _add(scheduler, 1, 8)
    tail = _add(scheduler, 2, _WINDOW - 4)
    scheduler.schedule()
    assert scheduler.schedule().num_scheduled_tokens == {regular.request_id: 6}
    scheduler.finish_requests([tail.request_id], RequestStatus.FINISHED_ABORTED)
    next_step = scheduler.schedule()
    if not next_step.total_num_scheduled_tokens:
        next_step = scheduler.schedule()
    assert next_step.num_scheduled_tokens == {regular.request_id: 6}


def test_real_prefill_of_six_tokens_is_not_decode(scheduler):
    regular = _add(scheduler, 1, 8)
    scheduler.schedule()
    prompt = _add(scheduler, 2, 6)
    assert scheduler.schedule().num_scheduled_tokens == {regular.request_id: 6}
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {prompt.request_id: 6}
    assert not output.scheduled_spec_decode_tokens
