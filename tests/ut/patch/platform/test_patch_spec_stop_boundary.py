# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.patch.platform import patch_spec_stop_boundary


def _make_ascend_config(*, requires_graph: bool):
    return SimpleNamespace(
        finegrained_tp_config=SimpleNamespace(requires_graph=lambda _vc: requires_graph),
    )


def _make_scheduler(
    *,
    max_model_len: int = 100,
    num_spec_tokens: int = 3,
    num_sampled_tokens_per_step: int = 1,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    async_scheduling: bool = False,
):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.max_model_len = max_model_len
    scheduler.num_spec_tokens = num_spec_tokens
    scheduler.num_sampled_tokens_per_step = num_sampled_tokens_per_step
    scheduler.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=async_scheduling)
    return scheduler


def _make_request(*, prompt_len: int, output_len: int, max_tokens: int) -> Request:
    request = Request(
        request_id="req-1",
        prompt_token_ids=[1] * prompt_len,
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
    )
    request.sampling_params.eos_token_id = 2
    request.status = RequestStatus.RUNNING
    for _ in range(output_len):
        request.append_output_token_ids(10)
    request.num_computed_tokens = prompt_len + output_len - 1
    return request


def test_sync_boundary_stops_before_clipping(monkeypatch):
    monkeypatch.setattr(
        patch_spec_stop_boundary,
        "get_ascend_config",
        lambda: _make_ascend_config(requires_graph=True),
    )
    scheduler = _make_scheduler(max_model_len=100, num_spec_tokens=3, async_scheduling=False)

    # num_tokens = 96 stays alive; next sync decode step still has room for 1 + 3 tokens.
    req = _make_request(prompt_len=80, output_len=15, max_tokens=20)
    new_tokens, stopped = scheduler._update_request_with_output(req, [11])
    assert not stopped
    assert new_tokens == [11]
    assert req.num_tokens == 96
    assert scheduler.max_model_len == 100
    assert 100 - (req.num_tokens - 1) - 1 == 1 + 3

    # Reaching num_tokens = 97 (100 - 3) stops cleanly before clipping.
    new_tokens, stopped = scheduler._update_request_with_output(req, [12])
    assert stopped
    assert new_tokens == [12]
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler.max_model_len == 100


def test_sync_straddling_acceptance_trims_excess_tokens(monkeypatch):
    monkeypatch.setattr(
        patch_spec_stop_boundary,
        "get_ascend_config",
        lambda: _make_ascend_config(requires_graph=True),
    )
    scheduler = _make_scheduler(max_model_len=100, num_spec_tokens=3, async_scheduling=False)
    req = _make_request(prompt_len=80, output_len=15, max_tokens=20)
    req.num_computed_tokens = 98

    new_tokens, stopped = scheduler._update_request_with_output(req, [11, 12, 13, 14])
    assert stopped
    assert new_tokens == [11, 12]
    assert req.num_tokens == 97
    assert req.num_computed_tokens == 96
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler.max_model_len == 100


def test_async_boundary_1m_benchmark(monkeypatch):
    monkeypatch.setattr(
        patch_spec_stop_boundary,
        "get_ascend_config",
        lambda: _make_ascend_config(requires_graph=True),
    )
    scheduler = _make_scheduler(max_model_len=1_048_576, num_spec_tokens=3, async_scheduling=True)

    # reserve = 2 * 3 + 1 = 7 -> stop_limit = 1_048_569.
    assert patch_spec_stop_boundary._get_spec_stop_reserve(scheduler) == 7

    # num_tokens = 1_048_568 stays alive; with 1 in-flight step (+3), room is 1 + 3.
    req = _make_request(prompt_len=1_024_000, output_len=24_567, max_tokens=124_576)
    new_tokens, stopped = scheduler._update_request_with_output(req, [11])
    assert not stopped
    assert new_tokens == [11]
    assert req.num_tokens == 1_048_568
    assert scheduler.max_model_len == 1_048_576
    assert 1_048_576 - (req.num_tokens + 3) - 1 == 1 + 3

    # Reaching num_tokens = 1_048_569 stops cleanly with FINISHED_LENGTH_CAPPED.
    new_tokens, stopped = scheduler._update_request_with_output(req, [12])
    assert stopped
    assert new_tokens == [12]
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler.max_model_len == 1_048_576


def test_restores_max_model_len_on_exception(monkeypatch):
    monkeypatch.setattr(
        patch_spec_stop_boundary,
        "get_ascend_config",
        lambda: _make_ascend_config(requires_graph=True),
    )
    scheduler = _make_scheduler(max_model_len=100, num_spec_tokens=3, async_scheduling=False)
    req = _make_request(prompt_len=80, output_len=10, max_tokens=20)
    req.pooling_params = object()  # check_stop asserts not request.pooling_params

    with pytest.raises(AssertionError):
        scheduler._update_request_with_output(req, [11])
    assert scheduler.max_model_len == 100


@pytest.mark.parametrize(
    ("num_spec", "num_sampled", "mode", "requires_graph", "raise_runtime_error"),
    [
        (0, 1, CUDAGraphMode.FULL_DECODE_ONLY, True, False),
        (3, 0, CUDAGraphMode.FULL_DECODE_ONLY, True, False),
        (3, 1, CUDAGraphMode.PIECEWISE, True, False),
        (3, 1, CUDAGraphMode.NONE, True, False),
        (3, 1, CUDAGraphMode.FULL_DECODE_ONLY, False, False),
        (3, 1, CUDAGraphMode.FULL_DECODE_ONLY, True, True),
    ],
)
def test_feature_gate_isolation(
    monkeypatch,
    num_spec,
    num_sampled,
    mode,
    requires_graph,
    raise_runtime_error,
):
    if raise_runtime_error:

        def _raise():
            raise RuntimeError("not initialized")

        monkeypatch.setattr(patch_spec_stop_boundary, "get_ascend_config", _raise)
    else:
        monkeypatch.setattr(
            patch_spec_stop_boundary,
            "get_ascend_config",
            lambda: _make_ascend_config(requires_graph=requires_graph),
        )

    scheduler = _make_scheduler(
        max_model_len=100,
        num_spec_tokens=num_spec,
        num_sampled_tokens_per_step=num_sampled,
        cudagraph_mode=mode,
        async_scheduling=False,
    )
    assert patch_spec_stop_boundary._get_spec_stop_reserve(scheduler) == 0

    req = _make_request(prompt_len=80, output_len=16, max_tokens=30)
    _, stopped = scheduler._update_request_with_output(req, [11])
    assert not stopped
    assert req.num_tokens == 97
    assert scheduler.max_model_len == 100


def test_apply_patch_is_idempotent():
    wrapped = Scheduler._update_request_with_output
    assert getattr(wrapped, "_ascend_spec_stop_boundary", False)
    patch_spec_stop_boundary._apply_patch()
    assert Scheduler._update_request_with_output is wrapped
