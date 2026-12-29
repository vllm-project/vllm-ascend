# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequestType, FinishReason
from vllm.v1.engine import core as engine_core
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.outputs import ModelRunnerOutput

from vllm_ascend.core.dsv41_encoder_only_prefill_scheduler import DeepseekV41CacheOnlyScheduler
from vllm_ascend.models.deepseek_v41 import encoder_only_prefill
from vllm_ascend.patch.platform import patch_dsv41_cache_only


def make_vllm_config(role="kv_producer", enabled=True):
    return SimpleNamespace(
        additional_config={"dsv41_encoder_only_prefill": enabled},
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config={}
        ),
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            enforce_eager=True,
            hf_text_config=SimpleNamespace(sliding_window=128),
        ),
        is_mm_encoder_only=False,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=True, scheduler_cls=None, disable_hybrid_kv_cache_manager=False
        ),
        speculative_config=None,
    )


def make_engine_core(config, *, batch_queue, **state):
    core = EngineCore.__new__(EngineCore)
    core.vllm_config = config
    core.batch_queue = batch_queue
    core.is_pooling_model = False
    vars(core).update(state)
    return core


@pytest.fixture
def ascend_config(monkeypatch):
    monkeypatch.setattr(
        encoder_only_prefill, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    return SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1))


@pytest.mark.parametrize(
    ("role", "enabled", "selects_scheduler"),
    [
        ("kv_producer", True, True),
        ("kv_consumer", True, False),
        ("kv_producer", False, False),
    ],
)
def test_cache_only_platform_selects_scheduler_for_enabled_producer(ascend_config, role, enabled, selects_scheduler):
    config = make_vllm_config(role, enabled)

    encoder_only_prefill._validate_dsv41_encoder_only_p_config(config, ascend_config)

    expected_cls = "vllm_ascend.core.dsv41_encoder_only_prefill_scheduler.DeepseekV41CacheOnlyScheduler"
    assert config.scheduler_config.scheduler_cls == (expected_cls if selects_scheduler else None)
    assert config.scheduler_config.async_scheduling is True
    assert config.is_mm_encoder_only is False


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_packed_handoff_requires_folded_candidate_cache(monkeypatch, ascend_config, role):
    profile = Mock()
    profile.supports.return_value = True
    monkeypatch.setattr(encoder_only_prefill, "get_current_hardware_profile", lambda: profile)
    config = make_vllm_config(role)
    config.model_config.hf_text_config.kv_source_layer_ids = [2, 20]
    config.model_config.hf_text_config.candidate_source_layer_id = 20
    encoder_only_prefill._validate_dsv41_encoder_only_p_config(config, ascend_config)

    names = [
        f"model.layers.{layer}.self_attn.{cache}" for layer in (2, 20) for cache in ("long_kv_cache", "indexer.k_cache")
    ]
    main = SimpleNamespace(layer_names=names, prefix_cacheable=True)
    swa = SimpleNamespace(layer_names=["model.layers.20.self_attn.swa_cache"], prefix_cacheable=False)
    with pytest.raises(ValueError, match="k_cache_folded"):
        encoder_only_prefill.configure_encoder_only_prefill_transfer_groups(config, [main, swa])
    names.append("model.layers.20.self_attn.indexer.k_cache_folded")
    encoder_only_prefill.configure_encoder_only_prefill_transfer_groups(config, [main, swa])
    assert main.enable_kv_transfer and not swa.enable_kv_transfer


@pytest.mark.parametrize(
    ("role", "error"),
    [("kv_producer", "Omit --speculative-config on P"), ("kv_consumer", None)],
)
def test_cache_only_speculative_config_by_role(ascend_config, role, error):
    config = make_vllm_config(role=role)
    spec = SimpleNamespace(use_dspark=lambda: True)
    config.speculative_config = spec

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        encoder_only_prefill._validate_dsv41_encoder_only_p_config(config, ascend_config)

    assert config.speculative_config is spec
    assert config.scheduler_config.scheduler_cls is None


def test_cache_only_platform_rejects_producer_with_pcp(ascend_config):
    config = make_vllm_config()
    config.parallel_config.prefill_context_parallel_size = 4

    with pytest.raises(ValueError, match="PP=PCP=1"):
        encoder_only_prefill._validate_dsv41_encoder_only_p_config(config, ascend_config)


def test_cache_only_producer_rejects_invalid_requests_in_mixed_input_batch(monkeypatch):
    requests = [
        SimpleNamespace(
            request_id=request_id,
            client_index=0,
            sampling_params=SimpleNamespace(extra_args={"kv_transfer_params": params} if params is not None else None),
        )
        for request_id, params in [
            ("missing-transfer-params", None),
            ("missing-remote-decode", {}),
            ("disabled-remote-decode", {"do_remote_decode": False}),
            ("valid-remote-decode", {"do_remote_decode": True}),
        ]
    ]
    core = EngineCoreProc.__new__(EngineCoreProc)
    core.vllm_config = make_vllm_config()
    core.vllm_config.model_config.enable_prompt_embeds = False
    core.vllm_config.parallel_config.distributed_executor_backend = "uni"
    core.tensor_ipc_receiver = None
    core.input_queue = SimpleQueue()
    core.output_queue = SimpleQueue()
    monkeypatch.setattr(core, "_make_ready_response", lambda: {})
    monkeypatch.setattr(patch_dsv41_cache_only, "_original_preprocess_add_request", lambda _, request: (request, 0))

    socket = Mock()
    add = EngineCoreRequestType.ADD
    socket.recv_multipart.side_effect = [[SimpleNamespace(buffer=add.value), request] for request in requests]
    poller = Mock()
    poller.poll.side_effect = [[(socket, 0)]] * len(requests) + [StopIteration]
    monkeypatch.setattr(engine_core.zmq, "Context", nullcontext)
    monkeypatch.setattr(engine_core.zmq, "Poller", lambda: poller)
    monkeypatch.setattr(engine_core, "make_zmq_socket", lambda *_args, **_kwargs: nullcontext(socket))
    decoder = SimpleNamespace(decode=lambda frames: frames[0])
    monkeypatch.setattr(engine_core, "MsgpackDecoder", lambda *_args, **_kwargs: decoder)

    # Stop polling after the batch has passed through the real input loop.
    with pytest.raises(StopIteration):
        core.process_input_sockets(["unused"], None, b"worker", Mock())

    for request in requests[:-1]:
        client_index, outputs = core.output_queue.get_nowait()
        assert client_index == request.client_index
        [output] = outputs.outputs
        assert output.request_id == request.request_id
        assert output.finish_reason == FinishReason.ERROR
        assert output.error is not None
        assert output.error.code == "validation_error"
        assert "kv_transfer_params.do_remote_decode=True" in output.error.message
    assert core.output_queue.empty()
    assert core.input_queue.get_nowait() == (add, (requests[-1], 0))
    assert core.input_queue.empty()


@pytest.mark.parametrize("failed", [False, True])
def test_cache_only_scheduler_scopes_the_core_completion_flag(monkeypatch, failed):
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    scheduler.is_mm_encoder_only = False
    caller_output = ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[]])

    def process(scheduler, _schedule, output):
        assert scheduler.is_mm_encoder_only
        assert output is caller_output
        if failed:
            raise ValueError("core failed")
        return {}

    monkeypatch.setattr(Scheduler, "update_from_output", process)
    if failed:
        with pytest.raises(ValueError, match="core failed"):
            scheduler.update_from_output(None, caller_output)
    else:
        assert scheduler.update_from_output(None, caller_output) == {}
    assert scheduler.is_mm_encoder_only is False


@pytest.mark.parametrize(
    ("num_computed_tokens", "num_new_tokens", "num_in_flight_tokens", "expected"),
    [(128, 128, 128, 128), (512, 88, 128, 0), (512, 88, 0, 88)],
)
def test_cache_only_scheduler_waits_for_earlier_chunks_before_scheduling_the_last(
    num_computed_tokens, num_new_tokens, num_in_flight_tokens, expected
):
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    scheduler.num_prefill_lookahead = 0
    scheduler.prefill_chunk_alignment = 1
    request = SimpleNamespace(num_tokens=600, num_prompt_tokens=600, num_in_flight_tokens=num_in_flight_tokens)

    clip_chunk = (
        scheduler._clip_prefill_chunk_end
        if hasattr(Scheduler, "_clip_prefill_chunk_end")
        else scheduler._reserve_prefill_lookahead
    )
    assert clip_chunk(request, num_computed_tokens, num_new_tokens) == expected


@pytest.mark.parametrize(
    ("role", "enabled", "cache_only"),
    [("kv_producer", True, True), ("kv_producer", False, False), ("kv_consumer", True, False)],
)
def test_batch_queue_selects_the_result_future_by_serving_mode(role, enabled, cache_only):
    batches = [
        SimpleNamespace(
            total_num_scheduled_tokens=128,
            pending_structured_output_tokens=False,
            has_structured_output_spec_decode=False,
        )
        for _ in range(2)
    ]
    execute_futures = [Future(), Future()]
    sample_futures = [Future(), Future()]
    runner_output = ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[] if cache_only else [7]])
    core = make_engine_core(
        make_vllm_config(role, enabled),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        deferred_step=None,
        is_mm_encoder_only=False,
        num_executed_steps=0,
        scheduler=Mock(),
        model_executor=Mock(),
        _pp_admission=False,
        _should_throttle_prefills=lambda: False,
        capture_iteration_details=lambda _: nullcontext(),
        log_error_detail=lambda _: nullcontext(),
        _untimed_iteration_details=Mock(),
        _wait_for_output=lambda future: future.result(timeout=0),
        _process_aborts_queue=Mock(),
        _attach_iteration_details=Mock(),
        _attach_weight_version=Mock(),
    )
    core.scheduler.schedule.side_effect = batches
    core.scheduler.update_from_output.return_value = {}
    core.model_executor.execute_model.side_effect = execute_futures
    core.model_executor.sample_tokens.side_effect = sample_futures

    assert core.step_with_batch_queue() == (None, True)
    result_futures = execute_futures if cache_only else sample_futures
    assert core.batch_queue[-1][0] is result_futures[0]
    core.scheduler.update_from_output.assert_not_called()
    execute_futures[0].set_result(runner_output if cache_only else None)
    if not cache_only:
        sample_futures[0].set_result(runner_output)
    assert core.step_with_batch_queue() == ({}, True)
    core.scheduler.update_from_output.assert_called_once_with(batches[0], runner_output)
    assert core.model_executor.sample_tokens.call_count == (0 if cache_only else 2)
    assert core.is_pooling_model is False


def test_cache_only_batch_queue_restores_pooling_flag_on_error(monkeypatch):
    def step(core):
        assert core.is_pooling_model is True
        raise RuntimeError("worker failed")

    monkeypatch.setattr(patch_dsv41_cache_only, "_original_step_with_batch_queue", step)
    core = make_engine_core(make_vllm_config(), batch_queue=deque(maxlen=2))

    with pytest.raises(RuntimeError, match="worker failed"):
        core.step_with_batch_queue()

    assert core.is_pooling_model is False
