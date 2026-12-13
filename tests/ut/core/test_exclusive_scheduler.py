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
from vllm.model_executor.models.opt import OPTForCausalLM
from vllm.model_executor.models.registry import _ModelInfo
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_ascend.core.exclusive_scheduler import ExclusiveLongPrefillAsyncScheduler
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, register_all_kvcache_specs


@dataclass(eq=False)
class SchedulingRequest:
    request_id: str
    num_tokens: int
    num_computed_tokens: int = 0
    is_prefill_chunk: bool = False
    has_encoder_inputs: bool = False
    use_structured_output: bool = False
    resumable: bool = False
    pooling_params: object | None = None
    num_output_placeholders: int = 0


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
    scheduler._last_exclusive_step = None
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
    request = SchedulingRequest("long", 4097, 4096, is_prefill_chunk=True)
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
def native_scheduler(tmp_path, request):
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
    # Inspect OPT in this process so the CPU mocks also apply to model discovery.
    model_info = _ModelInfo.from_model_cls(OPTForCausalLM)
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
    num_blocks = getattr(request, "param", 2048)
    config.cache_config.num_gpu_blocks = num_blocks
    kv_config = KVCacheConfig(
        num_blocks=num_blocks,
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


@pytest.mark.parametrize(
    "index_topk,budget,error",
    [(0, 64, "positive index_topk"), (2048, 128, "Unsupported topology")],
)
def test_invalid_configuration_releases_event_publishers(native_scheduler, index_topk, budget, error):
    config = native_scheduler.vllm_config
    config.model_config.hf_text_config.index_topk = index_topk
    config.scheduler_config.max_num_batched_tokens = budget
    with (
        patch("vllm.v1.core.sched.scheduler.EventPublisherFactory.create") as create,
        pytest.raises(ValueError, match=error),
    ):
        ExclusiveLongPrefillAsyncScheduler(
            vllm_config=config,
            kv_cache_config=native_scheduler.kv_cache_config,
            structured_output_manager=native_scheduler.structured_output_manager,
            block_size=16,
        )
    # vLLM 0.34 creates only a KV publisher, newer versions also create one for EC.
    assert create.return_value.shutdown.call_count == create.call_count


def native_request(request_id, num_tokens=4, *, max_tokens=128, resumable=False, grammar_future=None):
    sampling_params = SamplingParams(max_tokens=max_tokens, stop_token_ids=[7])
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
    runner_output: dict[str, list | dict] = {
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
    futures: list[Future[object]] = [Future() for _ in range(5)]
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


@pytest.mark.parametrize("stream", [False, True])
def test_pending_grammar_backlog_does_not_require_polling(native_scheduler, stream):
    scheduler = native_scheduler
    if stream:
        idle_streams(scheduler)
    scheduler.add_request(native_request("short"))
    futures: list[Future[object]] = [Future() for _ in range(1000)]
    for index, future in enumerate(futures):
        scheduler.add_request(native_request(str(index), grammar_future=future))

    handler = AsyncScheduler._handle_blocked_waiting_request
    with patch.object(AsyncScheduler, "_handle_blocked_waiting_request", autospec=True, side_effect=handler) as ready:
        for expected, throttle in ((4, False), (1, False), (1, True)):
            output = scheduler.schedule(throttle_prefills=throttle)
            assert output.num_scheduled_tokens == {"short": expected}
            complete_step(scheduler, output, {"short": [1]})
        # Only the short prefill and, when present, one streaming check per step.
        assert ready.call_count == (4 if stream else 1)

    futures[-1].set_result(object())
    assert scheduler.schedule().num_scheduled_tokens == {"short": 1, "999": 4}


@pytest.mark.parametrize("failed", [False, True])
def test_aborted_grammar_does_not_hide_replacement(native_scheduler, failed):
    scheduler = native_scheduler
    aborted: Future[object] = Future()
    scheduler.add_request(native_request("same", grammar_future=aborted))
    if failed:
        aborted.set_exception(ValueError("invalid grammar"))
        scheduler.schedule()
        assert "same" in scheduler.grammar_compile_error_reqs
    scheduler.finish_requests("same", RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(native_request("same"))
    assert not scheduler.grammar_compile_error_reqs
    assert scheduler.schedule().num_scheduled_tokens == {"same": 4}
    if not failed:
        aborted.set_result(object())


def test_grammar_ready_before_its_callback_does_not_hide_next_request(native_scheduler):
    scheduler = native_scheduler
    future: Future[object] = Future()
    batches = []
    # A future publishes its result before running callbacks in registration order.
    future.add_done_callback(lambda _: batches.append(scheduler.schedule().num_scheduled_tokens))
    scheduler.add_request(native_request("grammar", grammar_future=future))
    scheduler.add_request(native_request("short"))
    future.set_result(object())
    assert batches == [{"grammar": 4, "short": 4}]


def test_failed_grammar_uses_native_error_cleanup(native_scheduler):
    scheduler = native_scheduler
    future: Future[object] = Future()
    failed = native_request("failed", grammar_future=future)
    long_request = native_request("long", 4096)
    scheduler.add_request(failed)
    scheduler.add_request(long_request)
    future.set_exception(ValueError("invalid grammar"))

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
    future: Future[object] = Future()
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
    future: Future[object] = Future()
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


@pytest.mark.parametrize("native_scheduler", [514], indirect=True)
@pytest.mark.parametrize(
    "active_len,active_steps,head_len,grant",
    [(2048, 32, 8000, 1), (4096, 4, 8000, 64), (8000, 98, 2048, 64)],
)
def test_kv_blocked_head_does_not_idle_running_work(native_scheduler, active_len, active_steps, head_len, grant):
    scheduler = native_scheduler
    active = native_request("active", active_len)
    scheduler.add_request(active)
    for _ in range(active_steps):
        output = scheduler.schedule()
        complete_step(scheduler, output, {} if active.is_prefill_chunk else {"active": [2]})

    # 513 usable blocks. The head fits alone but not alongside the active
    # request. Neither the decode nor a running long prefill should lose a turn.
    head, tail = native_request("head", head_len), native_request("tail")
    scheduler.add_request(head)
    scheduler.add_request(tail)
    for _ in range(6):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {"active": grant}
        complete_step(scheduler, output, {"active": [2]} if grant == 1 else {})
        assert list(scheduler.waiting) == [head, tail]

    scheduler.finish_requests(active.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().num_scheduled_tokens == {"head": 64}


@pytest.mark.parametrize("native_scheduler", [514], indirect=True)
@pytest.mark.parametrize(
    "update_len,reserve_full,watermark,expected",
    [(7680, True, 0, "stream-0"), (7680, True, 1, "long"), (7744, False, 0, "stream-0")],
)
def test_streaming_head_admission_counts_held_blocks(native_scheduler, update_len, reserve_full, watermark, expected):
    scheduler = native_scheduler
    (session,) = idle_streams(scheduler)
    scheduler.add_request(native_request("long", 4096))
    for _ in range(8):
        complete_step(scheduler, scheduler.schedule(), {})
    # The stream already holds one block. After eight long chunks, 480
    # blocks remain, exactly enough for a 7680-token extension.
    scheduler.scheduler_reserve_full_isl = reserve_full
    scheduler.kv_cache_manager.watermark_blocks = watermark
    scheduler.add_request(native_request(session.request_id, update_len, resumable=True))
    assert scheduler.schedule().num_scheduled_tokens == {expected: 64}


def test_final_inflight_output_does_not_claim_a_decode_turn(native_scheduler):
    scheduler = native_scheduler
    first = native_request("first", 2049, max_tokens=1)
    scheduler.add_request(first)
    scheduler.add_request(native_request("second", 4096))
    # Allow up to two turns per chunk. Leave the final output in flight.
    for _ in range(2 * 33):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens
        if output.num_scheduled_tokens == {"first": 1}:
            break
        complete_step(scheduler, output, {})
    assert first.num_output_placeholders == 1
    assert scheduler.schedule().num_scheduled_tokens == {"second": 64}


def test_prefill_cadence_keeps_decode_running(native_scheduler):
    scheduler = native_scheduler
    # vLLM 0.34 keeps the interval in the scheduler. Newer versions pass
    # throttle_prefills from the engine for each non-release step.
    local_cadence = hasattr(scheduler, "local_prefill_interval")
    if local_cadence:
        scheduler.local_prefill_interval = 3
        scheduler.last_prefill_step = -3
    scheduler.add_request(native_request("short"))
    complete_step(scheduler, scheduler.schedule(), {"short": [1]})
    scheduler.add_request(native_request("long", 4096))

    for step in range(1, 7):
        deferred = step % 3 != 0
        output = scheduler.schedule(throttle_prefills=deferred and not local_cadence)
        assert output.num_scheduled_tokens == ({"short": 1} if deferred else {"long": 64})
        complete_step(scheduler, output, {"short": [2]} if deferred else {})


def test_throttled_decode_does_not_consume_a_short_prefill_turn(native_scheduler):
    scheduler = native_scheduler
    local_cadence = hasattr(scheduler, "local_prefill_interval")
    if local_cadence:
        scheduler.local_prefill_interval = 3
        scheduler.last_prefill_step = -3
    for name, length in (("decode", 4), ("short", 64), ("long", 4096)):
        scheduler.add_request(native_request(name, length))

    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"decode": 4, "short": 60}
    complete_step(scheduler, first, {"decode": [1]})
    exclusive = scheduler.schedule()
    assert exclusive.num_scheduled_tokens == {"long": 64}
    complete_step(scheduler, exclusive, {})

    for step in range(1, 4):
        output = scheduler.schedule(throttle_prefills=step < 3 and not local_cadence)
        if "short" in output.num_scheduled_tokens:
            assert output.num_scheduled_tokens == {"decode": 1, "short": 4}
            return
        assert output.num_scheduled_tokens == {"decode": 1}
        complete_step(scheduler, output, {"decode": [2]})
    pytest.fail("the next eligible step did not finish the short prefill")


def test_exclusive_turn_leaves_ineligible_fcfs_tail_untouched(native_scheduler):
    scheduler = native_scheduler
    blocked = native_request("blocked", grammar_future=Future())
    short = native_request("short")
    longs = [native_request(f"long-{index}", 2049) for index in range(16)]
    for request in [blocked, short, *longs]:
        scheduler.add_request(request)

    # A zero token grant in the upstream waiting loop scans and requeues
    # the entire tail. Only the requests being admitted should reach KV lookup.
    with patch.object(scheduler, "_get_local_prefix_cache_hit", wraps=scheduler._get_local_prefix_cache_hit) as lookup:
        for expected, num_admitted in (({"short": 4}, 0), ({"long-0": 64}, 1), ({"short": 1}, 1)):
            assert scheduler.schedule().num_scheduled_tokens == expected
            assert list(scheduler.waiting) == [blocked, *longs[num_admitted:]]
            assert scheduler.deferred_waiting == {blocked}
        assert [call.args[0] for call in lookup.call_args_list] == [short, longs[0]]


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


@pytest.mark.parametrize("prompt_len", [2049, 2040])
def test_preemption_isolates_replayed_output_until_decode(native_scheduler, prompt_len):
    scheduler = native_scheduler
    replay = native_request("replay", prompt_len)
    scheduler.add_request(replay)
    for _ in range((prompt_len - 1) // 64):
        complete_step(scheduler, scheduler.schedule(), {})
    for _ in range(10):
        complete_step(scheduler, scheduler.schedule(), {"replay": [2]})

    # Both histories now exceed index_topk, but normal decode can still batch.
    scheduler.add_request(native_request("short"))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"replay": 1, "short": 4}
    complete_step(scheduler, output, {"replay": [2], "short": [3]})
    scheduler.running.remove(replay)
    scheduler._preempt_request(replay, timestamp=0)

    for _ in range(32):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {"replay": 64}
        complete_step(scheduler, output, {})
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {"short": 1}
        complete_step(scheduler, output, {"short": [3]})

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"replay": prompt_len + 11 - 2048}
    complete_step(scheduler, output, {"replay": [2]})
    assert scheduler.schedule().num_scheduled_tokens == {"short": 1, "replay": 1}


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
