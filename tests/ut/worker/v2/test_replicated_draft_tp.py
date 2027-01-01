# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode, SpeculativeConfig
from vllm.distributed import parallel_state as vllm_parallel_state
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import model_runner as upstream_model_runner
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig, EagleSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import StandaloneARSpeculatorConfig

from vllm_ascend.distributed.parallel_state import single_tp_rank
from vllm_ascend.patch.worker import patch_model_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.spec_decode import (
    init_speculator,
    is_replicated_draft,
    validate_replicated_draft,
)
from vllm_ascend.worker.v2.spec_decode.standalone_ar import speculator as standalone_ar_module


def _make_spec_config(
    *,
    method: str,
    speculator_config_cls,
    target_tp: int,
    draft_tp: int,
    draft_dcp: int = 1,
    draft_ep: bool = False,
):
    return SimpleNamespace(
        method=method,
        enforce_eager=False,
        custom_method=None,
        speculator_config=speculator_config_cls,
        draft_decode_context_parallel_size=draft_dcp,
        draft_parallel_config=SimpleNamespace(
            tensor_parallel_size=draft_tp,
            enable_expert_parallel=draft_ep,
        ),
        target_parallel_config=SimpleNamespace(
            tensor_parallel_size=target_tp,
        ),
    )


def test_single_tp_rank_switches_and_restores_tp_group(monkeypatch):
    tp_group = SimpleNamespace(world_size=4, rank_in_group=2)
    pp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(vllm_parallel_state, "_TP", tp_group)
    monkeypatch.setattr(vllm_parallel_state, "_PP", pp_group)
    monkeypatch.setattr(vllm_parallel_state, "single_tp_rank", None, raising=False)

    assert vllm_parallel_state.get_tp_group() is tp_group
    with single_tp_rank():
        assert vllm_parallel_state.get_tp_group() is pp_group
        assert vllm_parallel_state.get_tp_group().world_size == 1
        # Nested entry is a no-op and preserves restoration on outer exit.
        with single_tp_rank():
            assert vllm_parallel_state.get_tp_group() is pp_group
        assert vllm_parallel_state.get_tp_group() is pp_group
    assert vllm_parallel_state.get_tp_group() is tp_group


def test_single_tp_rank_restores_tp_group_on_exception(monkeypatch):
    tp_group = SimpleNamespace(world_size=4, rank_in_group=1)
    pp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(vllm_parallel_state, "_TP", tp_group)
    monkeypatch.setattr(vllm_parallel_state, "_PP", pp_group)
    monkeypatch.setattr(vllm_parallel_state, "single_tp_rank", None, raising=False)

    with pytest.raises(RuntimeError, match="boom"), single_tp_rank():
        assert vllm_parallel_state.get_tp_group() is pp_group
        raise RuntimeError("boom")
    assert vllm_parallel_state.get_tp_group() is tp_group


def test_single_tp_rank_requires_rank_local_pp_group(monkeypatch):
    tp_group = SimpleNamespace(world_size=4, rank_in_group=1)
    pp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    monkeypatch.setattr(vllm_parallel_state, "_TP", tp_group)
    monkeypatch.setattr(vllm_parallel_state, "_PP", pp_group)
    monkeypatch.setattr(vllm_parallel_state, "single_tp_rank", None, raising=False)

    with pytest.raises(AssertionError), single_tp_rank():
        pass
    assert vllm_parallel_state.get_tp_group() is tp_group


@pytest.mark.parametrize("replicate", [False, True])
def test_npu_model_runner_draft_context_switches_tp_only_when_replicated(monkeypatch, replicate):
    tp_group = SimpleNamespace(world_size=4, rank_in_group=3)
    pp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    pp_single = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(vllm_parallel_state, "_TP", tp_group)
    monkeypatch.setattr(vllm_parallel_state, "_PP", pp_group)
    monkeypatch.setattr(vllm_parallel_state, "_PP_SINGLE_STAGE", pp_single)
    monkeypatch.setattr(vllm_parallel_state, "single_tp_rank", None, raising=False)

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._draft_workspace_lane = 0
    runner._replicate_draft = replicate

    with runner.draft_context():
        assert vllm_parallel_state.get_pp_group() is pp_single
        if replicate:
            assert vllm_parallel_state.get_tp_group() is pp_single
            assert vllm_parallel_state.get_tp_group().world_size == 1
        else:
            assert vllm_parallel_state.get_tp_group() is tp_group

    assert vllm_parallel_state.get_pp_group() is pp_group
    assert vllm_parallel_state.get_tp_group() is tp_group


@pytest.mark.parametrize(
    ("method", "config_cls"),
    [
        ("dflash", DFlashSpeculatorConfig),
        ("dspark", DSparkSpeculatorConfig),
        ("eagle", EagleSpeculatorConfig),
        ("eagle3", Eagle3SpeculatorConfig),
        ("mtp", MTPSpeculatorConfig),
    ],
)
def test_replicated_draft_rejects_non_standalone_methods(method, config_cls):
    spec = _make_spec_config(method=method, speculator_config_cls=config_cls, target_tp=4, draft_tp=1)
    assert is_replicated_draft(spec)
    with pytest.raises(ValueError, match="Only a standalone draft can use draft_tensor_parallel_size=1"):
        validate_replicated_draft(spec)
    with pytest.raises(ValueError, match="Only a standalone draft can use draft_tensor_parallel_size=1"):
        init_speculator(SimpleNamespace(speculative_config=spec), torch.device("cpu"))


@pytest.mark.parametrize(
    ("draft_dcp", "draft_ep"),
    [
        (2, False),
        (1, True),
    ],
)
def test_replicated_standalone_draft_rejects_dcp_or_ep(draft_dcp, draft_ep):
    spec = _make_spec_config(
        method="draft_model",
        speculator_config_cls=StandaloneARSpeculatorConfig,
        target_tp=4,
        draft_tp=1,
        draft_dcp=draft_dcp,
        draft_ep=draft_ep,
    )
    with pytest.raises(ValueError, match="Replicated drafts need DCP=1 and EP disabled"):
        validate_replicated_draft(spec)


def test_replicated_standalone_draft_validation_accepts_valid_config():
    spec = _make_spec_config(
        method="draft_model",
        speculator_config_cls=StandaloneARSpeculatorConfig,
        target_tp=4,
        draft_tp=1,
        draft_dcp=1,
        draft_ep=False,
    )
    assert is_replicated_draft(spec)
    validate_replicated_draft(spec)


def test_matching_tp_skips_replicated_draft_validation():
    for target_tp, draft_tp in ((1, 1), (4, 4)):
        spec = _make_spec_config(
            method="dflash",
            speculator_config_cls=DFlashSpeculatorConfig,
            target_tp=target_tp,
            draft_tp=draft_tp,
        )
        assert not is_replicated_draft(spec)
        validate_replicated_draft(spec)


def test_standalone_ar_load_draft_model_uses_tp1_parallel_config_for_metadata():
    speculator = object.__new__(standalone_ar_module.AscendStandaloneARSpeculator)
    target_parallel = SimpleNamespace(tensor_parallel_size=4, rank=3, data_parallel_index=1)
    draft_parallel = SimpleNamespace(tensor_parallel_size=1, rank=3, data_parallel_index=1)
    spec = _make_spec_config(
        method="draft_model",
        speculator_config_cls=StandaloneARSpeculatorConfig,
        target_tp=4,
        draft_tp=1,
    )
    runner_vllm_config = SimpleNamespace(
        parallel_config=target_parallel,
        speculative_config=spec,
        model_config=SimpleNamespace(max_model_len=64),
    )
    speculator.vllm_config = runner_vllm_config
    speculator.speculative_config = spec
    speculator.expanded_positions = torch.arange(4)
    speculator.input_buffers = SimpleNamespace(positions=torch.arange(2))
    draft_model = torch.nn.Module()

    def _fake_parent_load(target_model, target_attn_layer_names):
        speculator._draft_vllm_config = SimpleNamespace(parallel_config=draft_parallel)
        return draft_model

    with patch.object(
        standalone_ar_module.StandaloneARSpeculator,
        "load_draft_model",
        side_effect=_fake_parent_load,
    ):
        loaded = speculator.load_draft_model(torch.nn.Module(), set())

    assert loaded is draft_model
    # Runner's original VllmConfig is untouched; speculator now uses TP=1 parallel_config.
    assert runner_vllm_config.parallel_config is target_parallel
    assert speculator.vllm_config is not runner_vllm_config
    assert speculator.vllm_config.parallel_config is draft_parallel

    qsl = np.array([0, 2, 4], dtype=np.int32)
    with (
        patch.object(standalone_ar_module, "build_attn_metadata_wrapper", return_value=nullcontext()),
        patch.object(standalone_ar_module, "build_attn_metadata_factory", return_value=nullcontext()) as factory,
        patch.object(standalone_ar_module.StandaloneARSpeculator, "_build_attn_metadata", return_value={}),
    ):
        speculator._build_attn_metadata(2, object(), qsl, torch.tensor([8, 8], dtype=torch.int32), step=0)

    assert factory.call_args.kwargs["parallel_config"] is draft_parallel


@pytest.mark.parametrize("replicate", [False, True])
def test_initialize_kv_cache_wraps_draft_attn_and_graph_init_in_draft_context(monkeypatch, replicate):
    in_draft_ctx = False
    observed: list[tuple[str, bool]] = []

    class _FakeSpeculator(DraftModelSpeculator):
        def __init__(self):
            self.draft_attn_layer_names = {"draft.attn"}
            self.speculative_config = SimpleNamespace(prefill_context_kv_only=False)
            self.attn_groups = []
            self.pcp_manager = None

        def load_draft_model(self, *args, **kwargs):
            return torch.nn.Module()

        def propose(self, *args, **kwargs):
            return torch.empty(0)

        def capture(self):
            return None

        def set_attn(self, *args, **kwargs):
            observed.append(("set_attn", in_draft_ctx))

        def init_cudagraph_manager(self, mode):
            observed.append(("init_cudagraph_manager", in_draft_ctx))

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._replicate_draft = replicate
    runner.parallel_config = SimpleNamespace(
        cp_kv_cache_interleave_size=1,
        prefill_context_parallel_size=1,
    )
    runner.max_model_len = 128
    runner.is_encoder_decoder = False
    runner.max_num_reqs = 4
    runner.max_num_tokens = 16
    runner.device = torch.device("cpu")
    runner.dcp_size = 1
    runner.dcp_rank = 0
    runner.pcp_manager = None
    runner.sparse_kv_offload_manager = None
    runner.speculator = _FakeSpeculator()
    runner.jit_warmup_registry = SimpleNamespace(activate=nullcontext)
    runner.model_state = SimpleNamespace(
        get_additional_cg_support=lambda: (),
        initialize_kv_cache=MagicMock(),
        num_new_sampled_tokens_per_step=1,
    )
    runner.req_states = MagicMock()
    runner.input_buffers = SimpleNamespace(query_start_loc=torch.zeros(5, dtype=torch.int32))
    runner.vocab_size = 32
    runner.batch_sharder = None
    runner.model = torch.nn.Module()
    runner.decode_query_len = 2
    runner.lora_capture_cases = None
    runner.output_copy_stream = None
    runner.aux_output_connector = None
    runner.cache_config = SimpleNamespace(use_replayssm=False, kv_sharing_fast_prefill=False)
    runner.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.NONE,
        static_forward_context={},
        resolve_cudagraph_mode_and_sizes=MagicMock(return_value=CUDAGraphMode.NONE),
    )
    runner.vllm_config = SimpleNamespace(
        parallel_config=runner.parallel_config,
        mamba_config=SimpleNamespace(),
        attention_config=SimpleNamespace(hisparse_config=None),
        aux_output_config=SimpleNamespace(enabled=False),
        get_decode_cudagraph_query_lens=lambda q: {q: 4},
    )

    @contextmanager
    def _track_draft_context():
        nonlocal in_draft_ctx
        in_draft_ctx = True
        try:
            yield
        finally:
            in_draft_ctx = False

    runner.draft_context = _track_draft_context  # type: ignore[method-assign]

    cg_support = SimpleNamespace(
        min_cg_support=None,
        min_cg_attn_backend=None,
        narrow=lambda *args: cg_support,
    )
    monkeypatch.setattr(upstream_model_runner, "init_attn_backend", lambda *a, **k: ([], cg_support, []))
    monkeypatch.setattr(upstream_model_runner, "maybe_create_adaptive_verification_manager", lambda *a, **k: None)
    monkeypatch.setattr(upstream_model_runner, "BlockTables", MagicMock())
    monkeypatch.setattr(upstream_model_runner, "maybe_build_ubatch_runner", lambda *a, **k: None)
    monkeypatch.setattr(upstream_model_runner, "initialize_mamba_ssu_backend", lambda *a, **k: None)
    monkeypatch.setattr(upstream_model_runner, "is_breakable_cudagraph_enabled", lambda *a, **k: False)
    monkeypatch.setattr(upstream_model_runner, "has_compiled_submodule", lambda *a, **k: False)
    monkeypatch.setattr(upstream_model_runner, "ModelCudaGraphManager", MagicMock())
    monkeypatch.setattr(upstream_model_runner, "check_attention_cp_compatibility", lambda *a, **k: None)
    monkeypatch.setattr(upstream_model_runner, "init_kv_cache", lambda *a, **k: {})

    kv_cache_config = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    patch_model_runner.initialize_kv_cache(runner, kv_cache_config, is_profiling=True)

    assert observed == [("set_attn", replicate), ("init_cudagraph_manager", replicate)]
    assert not in_draft_ctx


def test_speculative_config_replicate_draft_compile_factors():
    replicated = SpeculativeConfig.__new__(SpeculativeConfig)
    replicated.draft_parallel_config = SimpleNamespace(tensor_parallel_size=1)
    replicated.target_parallel_config = SimpleNamespace(tensor_parallel_size=4)
    assert replicated.replicate_draft is True

    sharded = SpeculativeConfig.__new__(SpeculativeConfig)
    sharded.draft_parallel_config = SimpleNamespace(tensor_parallel_size=4)
    sharded.target_parallel_config = SimpleNamespace(tensor_parallel_size=4)
    assert sharded.replicate_draft is False

    uninitialized = SpeculativeConfig.__new__(SpeculativeConfig)
    assert uninitialized.replicate_draft is False

    with (
        patch("vllm.config.speculative.get_compile_factors", side_effect=lambda *a, **k: {}),
        patch.object(SpeculativeConfig, "uses_aux_hidden_states", False),
        patch.object(SpeculativeConfig, "speculator_config", SimpleNamespace(hash_factors=lambda: [])),
        patch.object(SpeculativeConfig, "resolved_draft_num_redundant_experts", None),
    ):
        for cfg in (replicated, sharded):
            cfg.draft_model_config = None
            cfg.target_model_config = None
            cfg.method = "draft_model"
        assert replicated.compile_factors().get("replicate_draft") is True
        assert "replicate_draft" not in sharded.compile_factors()
