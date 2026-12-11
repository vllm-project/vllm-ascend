# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.model_executor.models import ModelRegistry
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.kv_offload.utils import _fake_opt_model_info
from vllm_ascend.core.exclusive_scheduler import ExclusiveLongPrefillAsyncScheduler
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, register_all_kvcache_specs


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
    scheduler._waiting_readiness = {}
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


@pytest.fixture
def native_scheduler(tmp_path):
    """Run the real upstream scheduler and KV manager without executing a model."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "max_position_embeddings": 8192,
                "index_topk": 2048,
            }
        )
    )
    # Model inspection is unrelated to scheduling and otherwise launches an
    # unmocked subprocess. Reuse the CPU fixture metadata for the local OPT config.
    model_info = _fake_opt_model_info()
    with patch.object(ModelRegistry, "inspect_model_cls", return_value=(model_info, model_info.architecture)):
        model_config = ModelConfig(model=str(tmp_path), max_model_len=8192, skip_tokenizer_init=True)
    config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_model_len=8192,
            enable_chunked_prefill=True,
            async_scheduling=True,
            is_encoder_decoder=False,
            watermark=0.0,
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        device_config=DeviceConfig("cpu"),
    )
    # CPU platform setup disables asynchronous execution, but this fixture
    # exercises the real asynchronous scheduler without launching a worker.
    config.scheduler_config.async_scheduling = True
    config.cache_config.num_gpu_blocks = 2048
    kv_config = KVCacheConfig(
        num_blocks=2048,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32),
            )
        ],
    )
    register_all_kvcache_specs(config)
    return ExclusiveLongPrefillAsyncScheduler(
        vllm_config=config,
        kv_cache_config=kv_config,
        structured_output_manager=StructuredOutputManager(config),
        block_size=16,
    )


def native_request(request_id, num_tokens=4, *, resumable=False, grammar_future=None):
    sampling_params = SamplingParams(max_tokens=128, stop_token_ids=[7])
    if grammar_future is not None:
        sampling_params.structured_outputs = StructuredOutputsParams(choice=["yes", "no"])
    request = Request(
        request_id=request_id,
        prompt_token_ids=[1] * num_tokens,
        sampling_params=sampling_params,
        pooling_params=None,
        resumable=resumable,
    )
    if grammar_future is not None:
        request.structured_output_request.grammar = grammar_future
    return request


def complete_step(scheduler, output, token_ids):
    request_ids = list(output.num_scheduled_tokens)
    runner_output = {
        "req_ids": request_ids,
        "sampled_token_ids": [token_ids.get(request_id, []) for request_id in request_ids],
    }
    # vLLM 0.34 derives these indices instead of accepting them in the output.
    if "req_id_to_index" in ModelRunnerOutput.__dataclass_fields__:
        runner_output["req_id_to_index"] = {request_id: index for index, request_id in enumerate(request_ids)}
    return scheduler.update_from_output(
        output,
        ModelRunnerOutput(**runner_output),
    )


def idle_streams(scheduler, count=1):
    requests = [native_request(f"stream-{index}", resumable=True) for index in range(count)]
    for request in requests:
        scheduler.add_request(request)
    complete_step(scheduler, scheduler.schedule(), {request.request_id: [7] for request in requests})
    assert all(request.status == RequestStatus.WAITING_FOR_STREAMING_REQ for request in requests)
    assert list(scheduler.kv_holding_waiting) == requests
    assert scheduler.num_waiting_for_streaming_input == count
    return requests


@pytest.mark.parametrize("num_streams", [1, 3])
def test_streaming_waiters_do_not_starve_long_prefill(native_scheduler, num_streams):
    scheduler = native_scheduler
    streams = idle_streams(scheduler, num_streams)
    long_request = native_request("long", 4096)
    scheduler.add_request(long_request)

    assert [scheduler.schedule().num_scheduled_tokens for _ in range(5)] == [{"long": 64}] * 5
    assert long_request.num_computed_tokens == 320
    assert list(scheduler.kv_holding_waiting) == streams
    assert not scheduler._waiting_readiness


def test_streaming_waiter_long_and_short_make_concurrent_progress(native_scheduler):
    scheduler = native_scheduler
    streams = idle_streams(scheduler)
    long_request = native_request("long", 4096)
    short_request = native_request("short")
    scheduler.add_request(long_request)
    scheduler.add_request(short_request)

    assert [scheduler.schedule().num_scheduled_tokens for _ in range(5)] == [
        {"long": 64},
        {"short": 4},
        {"long": 64},
        {"short": 1},
        {"long": 64},
    ]
    assert scheduler.running == [long_request, short_request]
    assert list(scheduler.kv_holding_waiting) == streams


def test_unready_grammars_do_not_consume_admission_lookahead(native_scheduler):
    scheduler = native_scheduler
    futures = [Future() for _ in range(5)]
    blocked = [native_request(f"grammar-{index}", grammar_future=future) for index, future in enumerate(futures)]
    long_request = native_request("long", 4096)
    tail = native_request("tail")
    for request in [*blocked, long_request, tail]:
        scheduler.add_request(request)

    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}
    assert list(scheduler.waiting) == [*blocked, tail]
    assert scheduler.schedule().num_scheduled_tokens == {"tail": 4}
    assert list(scheduler.waiting) == blocked

    futures[0].set_result(object())
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}
    assert blocked[0].status == RequestStatus.WAITING
    assert scheduler.schedule().num_scheduled_tokens == {"tail": 1, "grammar-0": 4}
    assert list(scheduler.waiting) == blocked[1:]


def test_failed_grammar_uses_native_error_cleanup(native_scheduler):
    scheduler = native_scheduler
    future = Future()
    future.set_exception(ValueError("invalid grammar"))
    failed = native_request("failed", grammar_future=future)
    long_request = native_request("long", 4096)
    scheduler.add_request(failed)
    scheduler.add_request(long_request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"long": 64}
    assert set(scheduler.grammar_compile_error_reqs) == {"failed"}
    result = complete_step(scheduler, output, {})
    assert failed.status == RequestStatus.FINISHED_ERROR
    assert failed not in scheduler.waiting
    assert failed.request_id not in scheduler.requests
    assert not scheduler.grammar_compile_error_reqs
    error_output = result[0].outputs[0]
    assert error_output.request_id == "failed"
    assert error_output.error.code == "validation_error"


def test_readiness_side_effects_run_once_per_step(native_scheduler):
    scheduler = native_scheduler
    future = Future()
    blocked = native_request("blocked", grammar_future=future)
    short_request = native_request("short")
    long_request = native_request("long", 4096)
    for request in [blocked, short_request, long_request]:
        scheduler.add_request(request)
    handler = AsyncScheduler._handle_blocked_waiting_request
    with patch.object(AsyncScheduler, "_handle_blocked_waiting_request", autospec=True, side_effect=handler) as ready:
        assert scheduler.schedule().num_scheduled_tokens == {"short": 4}
        assert Counter(call.args[1] for call in ready.call_args_list) == {
            blocked: 1,
            short_request: 1,
            long_request: 1,
        }
        assert not scheduler._waiting_readiness
        future.set_result(object())
        ready.reset_mock()
        assert scheduler.schedule().num_scheduled_tokens == {"short": 1, "blocked": 4}
        assert Counter(call.args[1] for call in ready.call_args_list) == {blocked: 1, long_request: 1}


@pytest.mark.parametrize("drop_stale_output", [False, True])
def test_stale_output_waiter_obeys_native_resume_gate(native_scheduler, drop_stale_output):
    scheduler = native_scheduler
    previous = native_request("previous")
    scheduler.add_request(previous)
    pending = scheduler.schedule()
    scheduler.running.remove(previous)
    scheduler._preempt_request(previous, timestamp=0, drop_stale_output=drop_stale_output)
    assert previous.num_stale_output_tokens > 0
    long_request = native_request("long", 4096)
    scheduler.add_request(long_request)

    if drop_stale_output:
        assert scheduler.schedule().num_scheduled_tokens == {"previous": 4}
    else:
        assert scheduler.schedule().num_scheduled_tokens == {"long": 64}
        assert list(scheduler.waiting) == [previous]
        complete_step(scheduler, pending, {"previous": [2]})
        assert scheduler.schedule().num_scheduled_tokens == {"previous": 5}


@pytest.mark.parametrize("pause_state", [PauseState.PAUSED_NEW, PauseState.PAUSED_ALL])
def test_paused_scheduler_does_not_promote_waiting_grammar(native_scheduler, pause_state):
    scheduler = native_scheduler
    idle_streams(scheduler)
    decoding = native_request("decoding")
    scheduler.add_request(decoding)
    scheduler.schedule()
    future = Future()
    future.set_result(object())
    grammar = native_request("grammar", grammar_future=future)
    scheduler.add_request(grammar)
    scheduler.add_request(native_request("long", 4096))
    scheduler.set_pause_state(pause_state)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == ({"decoding": 1} if pause_state == PauseState.PAUSED_NEW else {})
    assert grammar.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    assert not scheduler._waiting_readiness
    scheduler.set_pause_state(PauseState.UNPAUSED)
    assert scheduler.schedule().num_scheduled_tokens == {"decoding": 1, "grammar": 4}
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}


def test_full_streaming_capacity_defers_admission_until_slot_freed(native_scheduler):
    scheduler = native_scheduler
    streams = idle_streams(scheduler, 4)
    scheduler.add_request(native_request("long", 4096))
    with patch.object(AsyncScheduler, "_handle_blocked_waiting_request", side_effect=AssertionError("no free slot")):
        assert scheduler.schedule().num_scheduled_tokens == {}
    scheduler.finish_requests(streams[0].request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}


def test_paused_new_still_resumes_kv_holding_session(native_scheduler):
    scheduler = native_scheduler
    (session,) = idle_streams(scheduler)
    scheduler.add_request(native_request("long", 4096))
    scheduler.set_pause_state(PauseState.PAUSED_NEW)
    scheduler.add_request(native_request(session.request_id, resumable=True))

    assert session.status == RequestStatus.WAITING
    assert session in scheduler.kv_holding_waiting
    assert scheduler.schedule().num_scheduled_tokens == {session.request_id: 4}
    assert [request.request_id for request in scheduler.waiting] == ["long"]
    scheduler.set_pause_state(PauseState.UNPAUSED)
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}


def test_real_scheduler_preserves_fcfs_mixed_batches_and_long_round_robin(native_scheduler):
    scheduler = native_scheduler
    short_requests = [native_request("short-0"), native_request("short-1")]
    long_requests = [native_request("long-0", 4096), native_request("long-1", 4096)]
    for request in [*short_requests, *long_requests]:
        scheduler.add_request(request)

    outputs = [scheduler.schedule().num_scheduled_tokens for _ in range(20)]
    assert outputs[0] == {"short-0": 4, "short-1": 4}
    assert outputs[1] == {"long-0": 64}
    assert set(scheduler.running) == set(short_requests + long_requests)
    long_turns = []
    for output in outputs[1:]:
        if "long-0" in output or "long-1" in output:
            assert len(output) == 1
            assert list(output.values()) == [64]
            long_turns.append(next(iter(output)))
        else:
            assert output == {"short-0": 1, "short-1": 1}
    assert Counter(long_turns[-6:]) == {"long-0": 3, "long-1": 3}
    assert all(left != right for left, right in zip(long_turns[-6:], long_turns[-5:]))


def test_real_scheduler_releases_isolation_after_last_prompt_token(native_scheduler):
    scheduler = native_scheduler
    short_request = native_request("short")
    long_request = native_request("long", 2049)
    scheduler.add_request(short_request)
    scheduler.add_request(long_request)

    long_chunks = []
    for _ in range(70):
        output = scheduler.schedule().num_scheduled_tokens
        if "long" in output:
            assert set(output) == {"long"}
            long_chunks.append(output["long"])
        if long_request.num_computed_tokens == long_request.num_prompt_tokens:
            break
    assert long_chunks == [64] * 32 + [1]
    assert scheduler.schedule().num_scheduled_tokens == {"short": 1, "long": 1}


def test_readiness_cache_is_cleared_after_schedule_failure(native_scheduler):
    scheduler = native_scheduler
    scheduler.add_request(native_request("long", 4096))
    with (
        patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError("failed dispatch")),
        pytest.raises(RuntimeError, match="failed dispatch"),
    ):
        scheduler.schedule()
    assert scheduler._owner is None
    assert scheduler._ordinary is None
    assert not scheduler._waiting_readiness
