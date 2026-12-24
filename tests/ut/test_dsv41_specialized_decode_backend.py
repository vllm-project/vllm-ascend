# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the unified ``decode_backend='latency_specialized'`` backend."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.models.deepseek_v41.low_latency import (
    is_specialized_decode_enabled,
    is_tp8_vocab_embedding_eligible,
    unsupported_specialized_decode_reasons,
    validate_specialized_decode_deployment,
)
from vllm_ascend.models.deepseek_v41.low_latency.attention import decode_rows, short_graph_eligible
from vllm_ascend.models.deepseek_v41.low_latency.engram import TP8DeviceEngramRuntime, try_fused_engram_layer_forward
from vllm_ascend.models.deepseek_v41.low_latency.executor import (
    DraftSpecializedDecoder,
    TargetSpecializedDecoder,
    _run_single_layer,
)
from vllm_ascend.models.deepseek_v41.low_latency.fused_layer import select_layer_front
from vllm_ascend.models.deepseek_v41.low_latency.runtime import DecodeMetadataReplay, LowLatencyGraphPolicy


def _valid_vllm_config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8, pipeline_parallel_size=1, data_parallel_size=1, enable_expert_parallel=False,
            decode_context_parallel_size=1, prefill_context_parallel_size=1, use_ubatching=False, use_sequence_parallel_moe=False,
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41", vocab_size=129280, hidden_size=5120, hc_mult=4), enable_sleep_mode=False),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=5, enable_adaptive_verification=False),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        lora_config=None,
    )


def test_validate_specialized_decode_accepts_valid_950dt_tp8():
    vc = _valid_vllm_config()
    with (
        patch("vllm_ascend.device.device_config.is_950", return_value=True),
        patch("vllm_ascend.utils.is_deepseek_v41", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.low_latency._check_kernel_wheel_abi", return_value=(True, "")),
    ):
        assert unsupported_specialized_decode_reasons(vc) == []
        validate_specialized_decode_deployment(vc)


@pytest.mark.parametrize(
    ("mutator", "expected_substr"),
    [
        (lambda vc: setattr(vc.parallel_config, "tensor_parallel_size", 4), "tensor parallel size 8"),
        (lambda vc: setattr(vc.parallel_config, "enable_expert_parallel", True), "tensor parallel size 8"),
        (lambda vc: setattr(vc.speculative_config, "method", "mtp"), "DSpark speculative decoding"),
        (lambda vc: setattr(vc.compilation_config, "cudagraph_mode", CUDAGraphMode.NONE), "FULL ACLGraph mode"),
        (lambda vc: setattr(vc, "lora_config", object()), "no LoRA"),
    ],
)
def test_validate_specialized_decode_fails_fast_on_unsupported_config(mutator, expected_substr):
    vc = _valid_vllm_config()
    mutator(vc)
    with (
        patch("vllm_ascend.device.device_config.is_950", return_value=True),
        patch("vllm_ascend.utils.is_deepseek_v41", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.low_latency._check_kernel_wheel_abi", return_value=(True, "")),
    ):
        with pytest.raises(ValueError, match=expected_substr):
            validate_specialized_decode_deployment(vc)


def test_switch_and_vocab_embedding_helpers():
    assert is_specialized_decode_enabled(SimpleNamespace(decode_backend="latency_specialized")) is True
    assert is_specialized_decode_enabled(SimpleNamespace(decode_backend="auto")) is False
    vc = _valid_vllm_config()
    with patch("vllm_ascend.models.deepseek_v41.low_latency.is_specialized_decode_enabled", return_value=True):
        assert is_tp8_vocab_embedding_eligible(vc.model_config.hf_config, vc.parallel_config) is True
        vc.parallel_config.tensor_parallel_size = 4
        assert is_tp8_vocab_embedding_eligible(vc.model_config.hf_config, vc.parallel_config) is False


def test_specialized_decoders_fallback_for_non_decode_shapes():
    t_model = SimpleNamespace(decoder_replay_layers=None, _mtp_hidden_buffer=None, start_layer=0, end_layer=1, layers=[object()])
    d_model = SimpleNamespace(use_sequence_parallel_moe=False, layers={"0": object()})
    with patch("vllm_ascend.models.deepseek_v41.low_latency.executor.is_specialized_decode_enabled", return_value=True):
        assert TargetSpecializedDecoder(t_model).try_forward(torch.zeros(12, dtype=torch.int64), torch.zeros(12, dtype=torch.int64), None) is None
        assert TargetSpecializedDecoder(t_model).try_forward(torch.zeros(6, dtype=torch.int64), torch.zeros(6, dtype=torch.int64), None, use_sequence_parallel=True) is None
        assert DraftSpecializedDecoder(d_model).try_forward(torch.zeros(6, dtype=torch.int64), torch.zeros(6, dtype=torch.int64)) is None
        d_model.use_sequence_parallel_moe = True
        assert DraftSpecializedDecoder(d_model).try_forward(torch.zeros(5, dtype=torch.int64), torch.zeros(5, dtype=torch.int64)) is None


def test_six_row_prefill_tail_skips_decode_boot():
    # A 2054-token prompt with a 2048-token budget finishes with six real prompt rows.
    swa = SimpleNamespace(num_reqs=1, num_actual_reqs=1, num_prefills=1)
    impl = SimpleNamespace(_get_layer_metadata=lambda metadata: SimpleNamespace(swa=metadata["swa"]))
    first = SimpleNamespace(self_attn=SimpleNamespace(v41_impl=impl))
    model = SimpleNamespace(
        decoder_replay_layers=None,
        _mtp_hidden_buffer=None,
        start_layer=0,
        end_layer=1,
        layers=[first],
        embed_input_ids=lambda _: pytest.fail("Prefill entered the decode executor"),
    )
    context = SimpleNamespace(attn_metadata={"swa": swa})
    with (
        patch("vllm_ascend.models.deepseek_v41.low_latency.executor.is_specialized_decode_enabled", return_value=True),
        patch("vllm.forward_context.is_forward_context_available", return_value=True),
        patch("vllm.forward_context.get_forward_context", return_value=context),
    ):
        result = TargetSpecializedDecoder(model).try_forward(torch.arange(6), torch.arange(2048, 2054), None)
    assert result is None


@pytest.mark.parametrize("active", [False, True])
def test_target_graph_with_bounded_replay_only_excludes_active_trimming(active):
    # MRV2 installs this object even on a full Decode capture, where no rows are trimmed.
    replay = SimpleNamespace(rows=torch.arange(6) if active else None, skip_decoder=False, context_factory=None)
    model = SimpleNamespace(
        decoder_replay_layers=replay,
        _mtp_hidden_buffer=None,
        start_layer=0,
        end_layer=1,
        layers=[object()],
        embed_input_ids=lambda _: pytest.fail("Unexpected HC boot"),
    )
    with (
        patch("vllm_ascend.models.deepseek_v41.low_latency.executor.is_specialized_decode_enabled", return_value=True),
        patch("vllm_ascend.models.deepseek_v41.low_latency.executor._decode_metadata", return_value=None) as metadata,
    ):
        assert TargetSpecializedDecoder(model).try_forward(torch.arange(6), torch.arange(6), None) is None
    assert metadata.call_count == int(not active)


@pytest.mark.parametrize("rows", [5, 6])
def test_declined_fusion_keeps_normalized_input_without_decode_packing(rows):
    hidden = torch.arange(rows)
    mixes = object()
    state = SimpleNamespace(attention_inputs=(hidden, mixes), attention_qkv=(object(), object()))
    strategy = SimpleNamespace(try_forward=lambda *args: None)

    def ordinary_layer(*args, mhc_state, **kwargs):
        assert mhc_state.attention_qkv is None
        return mhc_state.attention_inputs

    x, returned_mixes = _run_single_layer(strategy, ordinary_layer, None, None, None, None, None, state)
    assert x is hidden and returned_mixes is mixes


def test_six_row_prefill_engram_respects_ubmem_policy():
    hidden = torch.empty((6, 4, 5120), dtype=torch.bfloat16)
    rows = torch.empty((6, 6144), dtype=torch.bfloat16)
    with (
        patch("vllm_ascend.distributed.ubmem_comm.is_decode_or_capture", return_value=False),
        patch(
            "vllm_ascend.models.deepseek_v41.low_latency.engram._engram_wkv_weights",
            side_effect=AssertionError("Prefill entered the decode-only WKV path"),
        ),
    ):
        assert try_fused_engram_layer_forward(object(), hidden, rows, torch.ones(6, dtype=torch.bool), None) is None


def test_tp8_engram_warmup_projects_six_rows_without_mutating_static_lookup_buffers():
    graph = {"engram_query_start_loc": torch.zeros(2), "engram_valid_token_count": torch.zeros(1)}
    runtime = TP8DeviceEngramRuntime(1, torch.device("cpu"), graph_inputs=graph)
    buffers = {i: torch.zeros(128, 6144, dtype=torch.bfloat16) for i in (1, 14)}
    model = SimpleNamespace(model=object(), prepare_engram_graph_inputs=lambda _: {"engram_lookups": buffers})
    kwargs = dict(graph)

    def project(inner, lookups):
        assert inner is model.model and lookups is not buffers
        assert all(v.shape == (6, 6144) for v in lookups.values())
        lookups[1] = torch.empty(6, 3200)
        return {1: "ready"}

    with patch.object(runtime, "_project_pair", side_effect=project):
        runtime.prepare_before_forward(model, CUDAGraphMode.NONE, (), kwargs)
    assert kwargs["engram_pending"] == {1: "ready"}
    assert kwargs["engram_lookups"][1].shape == (6, 3200)
    assert buffers[1].shape == (128, 6144)


def test_front_selection_and_graph_policy():
    source_role = SimpleNamespace(is_kv_source=True, is_index_source=True, compress_ratio=1, uses_candidate_filter=False)
    consumer_role = SimpleNamespace(is_kv_source=False, is_index_source=True, compress_ratio=1, uses_candidate_filter=True)
    reuse_role = SimpleNamespace(is_kv_source=False, is_index_source=False, compress_ratio=1, uses_candidate_filter=False)
    assert select_layer_front(source_role, None, short_graph=False) == "mla_only"
    assert select_layer_front(consumer_role, 256, short_graph=True) == "consumer_short"
    assert select_layer_front(reuse_role, None, short_graph=False) == "r21_mla"

    swa = SimpleNamespace(num_reqs=1, num_actual_reqs=1, num_prefills=0, num_decodes=1, causal=True, global_metadata=None, dcp_read_layout=None, replay_block_table=None, is_runtime_idle_dp=False, num_actual_tokens=6, num_input_tokens=6)
    assert decode_rows(swa) == 6 and short_graph_eligible(swa, 512, full_graph=True) and not short_graph_eligible(swa, 513, full_graph=True)
    with patch("vllm_ascend.models.deepseek_v41.low_latency.runtime.is_specialized_decode_enabled", return_value=True):
        assert LowLatencyGraphPolicy.should_skip_compiled(has_target_policy=True, is_draft_model=False, is_draft_prefill=False, num_tokens=6)
        assert LowLatencyGraphPolicy.should_skip_compiled(has_target_policy=False, is_draft_model=True, is_draft_prefill=False, num_tokens=5)
        assert not LowLatencyGraphPolicy.should_skip_compiled(has_target_policy=True, is_draft_model=False, is_draft_prefill=False, num_tokens=12)
    assert DecodeMetadataReplay.key_for({"full_graph_mode": False}) is None
