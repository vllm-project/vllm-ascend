# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadataBuilder

from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLEMetadataBuilder


@pytest.mark.parametrize(("recover", "kda"), [(False, False), (True, False), (True, True)])
def test_ple_isolates_recovery_flags_without_mutating_target(monkeypatch, recover, kda):
    target = NS(cache_config=NS(use_replayssm=recover, use_kda_recoverssm=kda, block_size=1024))
    received = []

    def initialize(self, spec, names, config, device):
        received.append(config.cache_config)

    monkeypatch.setattr(PleShortConvAttentionMetadataBuilder, "__init__", initialize)
    AscendPLEMetadataBuilder(object(), ["model.layers.2.ple"], target, torch.device("cpu"))
    (ple,) = received
    assert (ple.use_replayssm, ple.use_kda_recoverssm, ple.block_size) == (False, False, 1024)
    assert (target.cache_config.use_replayssm, target.cache_config.use_kda_recoverssm) == (recover, kda)


def test_ple_idle_replay_clears_only_captured_request_views(monkeypatch):
    builder = object.__new__(AscendPLEMetadataBuilder)
    builder.use_spec_decode = builder.use_full_cuda_graph = True
    builder.vllm_config = NS(speculative_config=NS(enable_adaptive_verification=True))
    builder.spec_query_start_loc = torch.tensor([0, 8, 9, 12])
    builder.spec_state_indices_tensor = torch.tensor([5, 6, 7])
    builder.spec_sequence_masks = torch.ones(3, dtype=torch.bool)
    builder.num_accepted_tokens = torch.tensor([8, 1, 3])
    upstream = NS(num_spec_decodes=2)
    monkeypatch.setattr(PleShortConvAttentionMetadataBuilder, "build", lambda *args, **kwargs: upstream)
    common = NS(num_reqs=2, query_start_loc_cpu=torch.tensor([0, 1, 2]))
    builder.build(0, common)
    assert builder.num_accepted_tokens.tolist() == [8, 1, 3]
    upstream.num_spec_decodes = 0
    common.query_start_loc_cpu.zero_()
    builder.build(0, common)
    assert builder.spec_query_start_loc.tolist() == [0, 0, 0, 12]
    assert builder.spec_state_indices_tensor.tolist() == [0, 0, 7]
    assert builder.spec_sequence_masks.tolist() == [False, False, True]
    assert builder.num_accepted_tokens.tolist() == [1, 1, 3]


def test_ple_graph_keeps_previous_acceptance_across_base_only_step(monkeypatch):
    builder = object.__new__(AscendPLEMetadataBuilder)
    builder.use_spec_decode = builder.use_full_cuda_graph = True
    builder.num_spec = 7
    builder.num_speculative_blocks = 0
    builder.kv_cache_spec = object()
    builder.vllm_config = NS(
        speculative_config=NS(enable_adaptive_verification=True), cache_config=NS(enable_prefix_caching=False)
    )
    builder.decode_cudagraph_max_bs = 3
    builder.decode_cudagraph_max_tokens = 24
    builder.spec_query_start_loc = torch.empty(4, dtype=torch.int32)
    builder.spec_state_indices_tensor = torch.empty(3, dtype=torch.int32)
    builder.spec_sequence_masks = torch.empty(3, dtype=torch.bool)
    builder.num_accepted_tokens = torch.empty(3, dtype=torch.int32)
    monkeypatch.setattr(
        "vllm.v1.attention.backends.short_conv_attn.mamba_get_block_table_tensor", lambda table, *args: table
    )
    common = NS(
        num_reqs=3,
        num_actual_tokens=9,
        block_table_tensor=torch.tensor([[5], [7], [0]]),
        seq_lens=torch.tensor([40, 50, 0]),
        query_start_loc_cpu=torch.tensor([0, 5, 9, 9]),
    )
    for first, counts in ((8, [1, 1]), (1, [8, 1]), (8, [1, 6])):
        common.query_start_loc = torch.tensor([0, first, 9, 9], dtype=torch.int32)
        meta = builder.build(
            0,
            common,
            num_decode_draft_tokens_cpu=torch.tensor([first - 1, 8 - first, -1]),
            num_accepted_tokens=torch.tensor([*counts, 1]),
        )
        assert meta.spec_query_start_loc.data_ptr() == builder.spec_query_start_loc.data_ptr()
        assert meta.spec_query_start_loc.tolist() == [0, first, 9, 9]
        assert meta.spec_state_indices_tensor.tolist() == [5, 7, 0]
        assert meta.num_accepted_tokens.tolist() == [*counts, 1]


def test_ple_capture_bound_respects_verification_width_and_parallelism():
    config = NS(
        speculative_config=NS(enable_adaptive_verification=True, method="dflash", num_speculative_tokens=7),
        num_spec_tokens_for_verification=3,
        parallel_config=NS(decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1),
        attention_config=NS(hisparse_config=None),
    )
    builder = AscendPLEBackend.get_builder_cls()
    assert builder.get_varlen_cudagraph_max_query_len(config, NS()) == 4
    assert builder.get_varlen_cudagraph_max_query_len(config, NS(is_draft=True)) is None
    config.parallel_config.pipeline_parallel_size = 2
    assert builder.get_varlen_cudagraph_max_query_len(config, NS()) is None
    config.parallel_config.pipeline_parallel_size = 1
    config.attention_config.hisparse_config = NS()
    assert builder.get_varlen_cudagraph_max_query_len(config, NS()) is None


@pytest.mark.parametrize(
    ("enabled", "architecture", "tp", "k", "adaptive"),
    [
        (True, "DFlash2DraftModel", 2, 3, True),
        (True, "DFlash2DraftModel", 2, 7, True),
        (False, "DFlash2DraftModel", 2, 7, False),
        (True, "DFlashDraftModel", 2, 7, False),
        (True, "DFlash2DraftModel", 1, 7, False),
        (True, "DFlash2DraftModel", 2, 5, False),
    ],
)
def test_default_ple_factory_scopes_adaptive_backend(monkeypatch, enabled, architecture, tp, k, adaptive):
    config = NS(
        speculative_config=NS(
            enable_adaptive_verification=enabled,
            method="dflash",
            num_speculative_tokens=k,
            draft_model_config=NS(architectures=[architecture]),
        ),
        parallel_config=NS(
            tensor_parallel_size=tp,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        attention_config=NS(hisparse_config=None),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
    )
    monkeypatch.setattr(model, "get_ascend_device_type", lambda: model.AscendDeviceType.A3)
    monkeypatch.setattr(model, "vllm_version_is", lambda version: False)
    monkeypatch.setattr(model.Qwen4ExpPLELayer, "__init__", lambda self, *args, **kwargs: None)
    layer = model._build_ascend_ple(NS(), vllm_config=config)
    assert isinstance(layer, model.AscendAdaptivePLELayer) == adaptive
    if adaptive:
        assert layer.get_attn_backend().supports_device_cpu_query_lens_mismatch()

