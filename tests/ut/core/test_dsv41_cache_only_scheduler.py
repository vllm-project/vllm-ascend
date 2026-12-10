# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.exceptions import VLLMValidationError
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import ModelRunnerOutput

from vllm_ascend.core.dsv41_cache_only_scheduler import (
    DeepseekV41CacheOnlyScheduler,
    DeepseekV41DecodeReplayScheduler,
)
from vllm_ascend.models.deepseek_v41 import encoder_only_config
from vllm_ascend.patch.platform import patch_engine_core


def make_vllm_config(role="kv_producer", enabled=True):
    return SimpleNamespace(
        additional_config={"dsv41_encoder_only_prefill": enabled},
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config={}
        ),
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            enforce_eager=True,
            hf_text_config=SimpleNamespace(
                num_hidden_layers=40,
                kv_source_layer_ids=[2, 8, 14, 20],
                index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
                engram_layer_ids=[1, 14],
                sliding_window=128,
            ),
        ),
        is_mm_encoder_only=False,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=False, scheduler_cls=None, disable_hybrid_kv_cache_manager=False
        ),
        speculative_config=None,
    )


@pytest.mark.parametrize(
    ("role", "enabled", "selects_scheduler"),
    [
        ("kv_producer", True, True),
        ("kv_consumer", True, False),
        ("kv_producer", False, False),
    ],
)
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_cache_only_platform_selects_scheduler_for_enabled_producer(
    monkeypatch, role, enabled, selects_scheduler, async_scheduling
):
    config = make_vllm_config(role, enabled)
    config.scheduler_config.async_scheduling = async_scheduling
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    ascend_config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1))

    encoder_only_config._configure_dsv41_encoder_only_handoff(config, ascend_config)

    expected_cls = "vllm_ascend.core.dsv41_cache_only_scheduler.DeepseekV41CacheOnlyScheduler"
    assert config.scheduler_config.scheduler_cls == (expected_cls if selects_scheduler else None)
    assert config.scheduler_config.async_scheduling is async_scheduling
    assert config.is_mm_encoder_only is False


@pytest.mark.parametrize(
    ("dspark", "context_only", "accepted"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_cache_only_producer_requires_context_only_dspark(monkeypatch, dspark, context_only, accepted):
    config = make_vllm_config()
    spec = SimpleNamespace(use_dspark=lambda: dspark, prefill_context_kv_only=context_only)
    config.speculative_config = spec
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    ascend_config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1))

    if accepted:
        encoder_only_config._configure_dsv41_encoder_only_handoff(config, ascend_config)
        assert config.speculative_config is spec
    else:
        with pytest.raises(ValueError, match="prefill_context_kv_only"):
            encoder_only_config._configure_dsv41_encoder_only_handoff(config, ascend_config)


def test_cache_only_platform_rejects_producer_with_pcp(monkeypatch):
    config = make_vllm_config()
    config.parallel_config.prefill_context_parallel_size = 4
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )

    with pytest.raises(ValueError, match="PP=PCP=1"):
        encoder_only_config._configure_dsv41_encoder_only_handoff(config, SimpleNamespace())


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


def test_cache_only_scheduler_rejects_sampled_tokens():
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    with pytest.raises(RuntimeError, match="returned sampled tokens"):
        scheduler.update_from_output(None, ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[42]]))


@pytest.mark.parametrize(
    ("num_computed_tokens", "num_new_tokens", "num_in_flight_tokens", "expected"),
    [(128, 128, 128, 128), (512, 88, 128, 0), (512, 88, 0, 88)],
)
def test_cache_only_scheduler_waits_for_earlier_chunks_before_scheduling_the_last(
    num_computed_tokens, num_new_tokens, num_in_flight_tokens, expected
):
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    scheduler.num_prefill_lookahead = 0
    request = SimpleNamespace(num_tokens=600, num_prompt_tokens=600, num_in_flight_tokens=num_in_flight_tokens)

    assert scheduler._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens) == expected


def test_cache_only_batch_queue_consumes_execute_results_without_sampling():
    first_batch = SimpleNamespace(total_num_scheduled_tokens=128, pending_structured_output_tokens=False)
    second_batch = SimpleNamespace(total_num_scheduled_tokens=128, pending_structured_output_tokens=False)
    first_result, second_result = Future(), Future()
    runner_output = ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[]])
    core = SimpleNamespace(
        vllm_config=make_vllm_config(),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        deferred_step=None,
        is_mm_encoder_only=False,
        is_pooling_model=False,
        num_executed_steps=0,
        scheduler=Mock(),
        model_executor=Mock(),
        _should_throttle_prefills=lambda: False,
        capture_iteration_details=lambda _: nullcontext(),
        log_error_detail=lambda _: nullcontext(),
        _untimed_iteration_details=Mock(),
        _wait_for_output=lambda future: future.result(timeout=0),
        _process_aborts_queue=Mock(),
        _attach_iteration_details=Mock(),
        _attach_weight_version=Mock(),
    )
    core.vllm_config.scheduler_config.async_scheduling = True
    core.scheduler.schedule.side_effect = [first_batch, second_batch]
    core.scheduler.update_from_output.return_value = {}
    core.model_executor.execute_model.side_effect = [first_result, second_result]

    assert EngineCore.step_with_batch_queue(core) == (None, True)
    core.scheduler.update_from_output.assert_not_called()
    first_result.set_result(runner_output)
    assert EngineCore.step_with_batch_queue(core) == ({}, True)
    core.scheduler.update_from_output.assert_called_once_with(first_batch, runner_output)
    core.model_executor.sample_tokens.assert_not_called()
    assert core.is_pooling_model is False


@pytest.mark.parametrize(
    ("role", "enabled", "cache_only", "resumable", "error"),
    [
        ("kv_producer", True, True, False, None),
        ("kv_consumer", True, False, False, None),
        ("kv_producer", False, False, False, None),
        ("kv_producer", True, False, False, "cache-only remote decode request"),
        ("kv_producer", True, True, True, "non-resumable text prompt"),
    ],
)
def test_cache_only_preprocessing_validates_enabled_producer(monkeypatch, role, enabled, cache_only, resumable, error):
    core = SimpleNamespace(vllm_config=make_vllm_config(role, enabled))
    request = SimpleNamespace(
        mm_features=None,
        prompt_embeds=None,
        resumable=resumable,
        pooling_params=None,
        sampling_params=SimpleNamespace(
            prompt_logprobs=None,
            prompt_logprob_token_ids=None,
            extra_args={"kv_transfer_params": {"do_remote_decode": True, "cache_only": cache_only}},
        ),
    )
    original = Mock(return_value=(request, 0))
    monkeypatch.setattr(patch_engine_core, "_OriginalPreprocessAddRequest", original)

    if error is None:
        assert EngineCore.preprocess_add_request(core, request) == (request, 0)
        original.assert_called_once_with(core, request)
    else:
        with pytest.raises(VLLMValidationError, match=error):
            EngineCore.preprocess_add_request(core, request)
        original.assert_not_called()


@pytest.mark.parametrize("throttle_prefills", [False, True])
def test_decode_replay_preserves_the_coordinated_prefill_step(monkeypatch, throttle_prefills):
    scheduler = DeepseekV41DecodeReplayScheduler.__new__(DeepseekV41DecodeReplayScheduler)
    scheduler.prefill_capacity_bound = True
    output = object()

    def schedule(scheduler, throttle):
        assert throttle is throttle_prefills
        assert scheduler.prefill_capacity_bound is not throttle_prefills
        return output

    monkeypatch.setattr(AsyncScheduler, "schedule", schedule)
    assert scheduler.schedule(throttle_prefills) is output
