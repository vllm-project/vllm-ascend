# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import AttentionConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.dsa_v1 import AscendDSABackend, AscendDSAMetadata
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAMetadata
from vllm_ascend.models.kimi_k3 import kimi_k3_dspark
from vllm_ascend.models.kimi_k3.kimi_k3 import AscendKimiLinearModel
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.spec_decode import init_speculator
from vllm_ascend.worker.v2.spec_decode.dflash import aclgraph as graph
from vllm_ascend.worker.v2.spec_decode.dspark import speculator as shared
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def make_query_metadata(query_lengths):
    count = len(query_lengths)
    return SimpleNamespace(
        actual_seq_lengths_q=query_lengths,
        seq_lens_list=[5] * count,
        seq_lens=torch.full((count,), 5, dtype=torch.int32),
        seq_lens_cpu=torch.full((count,), 5, dtype=torch.int32),
        block_tables=torch.zeros(count, 1, dtype=torch.int32),
        block_table=torch.zeros(count, 1, dtype=torch.int32),
    )


def make_speculator():
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.model_state = SimpleNamespace(force_draft=False)
    spec.context_kv_only = False
    spec.dtype = torch.bfloat16
    spec.pcp_manager = None
    spec.enable_adaptive_verification = False
    spec.attn_architecture = "MLA"
    spec.attn_backends = {name: AscendMLABackend for name in ("draft.0", "draft")}
    spec.use_flashmla = False
    spec.use_dcp = False
    spec.requires_non_causal = True
    spec.vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(dtype=spec.dtype),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    spec.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(target_layer_ids=[0, 2], target_hidden_size=4, num_target_layers=2)
    )
    spec.vllm_config.speculative_config = SimpleNamespace(draft_model_config=spec.draft_model_config)
    # vLLM main (#62326) reads these overrides from the speculator's own config.
    spec.speculative_config = SimpleNamespace(  # type: ignore[assignment]
        moe_backend=None, attention_backend=None, kv_cache_dtype=None
    )
    spec.num_query_per_req = 5
    spec.input_buffers = SimpleNamespace(
        positions=torch.arange(20), seq_lens=torch.tensor([5, 0, 0, 0], dtype=torch.int32)
    )
    return spec


def test_dspark_without_pcp_reuses_target_sync(monkeypatch):
    """Without PCP partitioning, target sync covers the draft requests."""
    spec = make_speculator()
    spec.max_num_reqs = 4
    spec.max_num_tokens = 20
    batch = SimpleNamespace(num_reqs=4, is_prefilling_np=np.zeros(4, dtype=np.bool_))
    # Without PCP, both models use the same request layout.
    # Main adds the agreed query-length bound for varlen decode graphs.
    target_sync = DPSyncState(  # type: ignore[call-arg]
        num_tokens_across_dp=torch.tensor([4, 4]),
        uniform_token_count=1,
        max_query_len=None,
        eager=False,
        num_reqs=4,
    )

    spec.draft_graph_replay_metadata = {"previous_batch": object()}

    def parent_propose(self, *args, **kwargs):
        assert self.draft_graph_replay_metadata is None
        sync = args[11]
        assert sync is target_sync
        # Execute the actual upstream capacity check, not a duplicate of it.
        self._build_uniform_batch_dp_sync(sync, batch.num_reqs, self.num_query_per_req)
        return "draft"

    monkeypatch.setattr(DSparkSpeculator, "propose", parent_propose)
    # vLLM #60754 renamed `dp_sync` -> `dp_sync_state` on main.
    dp_sync_kwarg = "dp_sync_state"
    assert spec.propose(batch, *[None for _ in range(10)], **{dp_sync_kwarg: target_sync}) == "draft"


def make_target(materialized=False):
    return SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=4, hidden_size=4),
            aux_hidden_state_layers=(1, 3),
            dspark_aux_capture_materialized=materialized,
        ),
    )


def make_draft(config):
    draft = kimi_k3_dspark.AscendK3DSparkForCausalLM.__new__(kimi_k3_dspark.AscendK3DSparkForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.config = config
    return draft


class DerivedMLABackend(AscendMLABackend):
    pass


@pytest.mark.parametrize("target_backend", [AscendMLABackend, AscendAttentionBackend])
@pytest.mark.parametrize(
    "draft_backend,expected",
    [
        (AscendMLABackend, "MLA"),
        (DerivedMLABackend, "MLA"),
        (AscendAttentionBackend, "GQA"),
        (AscendDSABackend, None),
        (AscendSFABackend, None),
    ],
)
def test_shared_speculator_selects_draft_backend(monkeypatch, target_backend, draft_backend, expected):
    spec = initialize_attention(monkeypatch, draft_backend, target_backend)
    assert spec.attn_architecture == expected
    assert spec.attn_backends == {"draft": draft_backend}


@pytest.mark.parametrize(
    "choices,expected", [((True,), True), ((False,), False), ((True, True), True), ((True, False), False), ((), False)]
)
def test_dspark_flashmla_selection_requires_all_mla_groups(monkeypatch, choices, expected):
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.spec_decode.dflash.speculator._get_graph_update_backend", lambda _: AscendMLABackend
    )
    spec = initialize_attention(monkeypatch, AscendMLABackend, flashmla_choices=choices)
    assert spec.attn_architecture == "MLA"
    assert spec.use_flashmla is expected


@pytest.mark.parametrize(
    "model_type,draft_backend,expected",
    [
        ("glm5_next", AscendAttentionBackend, [109, 212, 0]),
        ("glm5_next_text", AscendAttentionBackend, [109, 212, 0]),
        ("glm5_next_text", AscendFlashAttentionBackend, None),
        ("qwen3", AscendAttentionBackend, None),
    ],
)
def test_dspark_gqa_uses_exact_host_lengths_only_for_glm5next_fia(monkeypatch, model_type, draft_backend, expected):
    spec = initialize_attention(monkeypatch, draft_backend, model_type=model_type)
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor([109, 212, 999], dtype=torch.int32))
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=torch.tensor([115, 215, 0], dtype=torch.int32))
    lengths = spec._prepare_draft_dcp_metadata_inputs(2, 3)
    assert (lengths.tolist() if lengths is not None else None) == expected


def initialize_attention(
    monkeypatch, draft_backend, target_backend=AscendMLABackend, flashmla_choices=(False,), *, model_type="qwen3"
):
    monkeypatch.setattr(draft_backend, "get_impl_cls", staticmethod(lambda: object))

    def init(self, config, device):
        self.vllm_config = config
        self.context_kv_only = False

    monkeypatch.setattr(DSparkSpeculator, "__init__", init)
    config = SimpleNamespace(
        attention_config=AttentionConfig(),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
        speculative_config=SimpleNamespace(
            method="dspark",
            enforce_eager=None,
            custom_method=None,
            speculator_config=SimpleNamespace(
                speculator_class="vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator"
            ),
            use_dspark=lambda: True,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=128),
    )
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: config))
    spec = init_speculator(config, torch.device("cpu"))
    assert type(spec) is AscendDSparkSpeculator
    assert spec.attn_architecture is None
    spec.vllm_config = config
    spec.draft_attn_layer_names = {"draft"}
    spec._context_slot_mappings = torch.zeros(1, dtype=torch.int64)
    target_groups = [[SimpleNamespace(backend=target_backend)]]
    draft_groups = [
        [],
        [
            AttentionGroup(
                draft_backend,
                ["draft"],
                MagicMock(),
                1,
                metadata_builders=[SimpleNamespace(flashmla_state=object() if enabled else None)],
            )
            for enabled in flashmla_choices
        ],
    ]

    def set_attn(self, model_state, kv_cache_config, block_tables, input_buffers, target_attn_groups, **_kwargs):
        assert target_attn_groups is target_groups
        self.attn_groups = draft_groups

    monkeypatch.setattr(DSparkSpeculator, "set_attn", set_attn)
    monkeypatch.setattr(shared, "set_current_vllm_config", lambda _: nullcontext())

    def get_layers(config, layer_type, layer_names):
        assert layer_names == ["draft"]
        return {"draft": SimpleNamespace(get_attn_backend=lambda: draft_backend)}

    monkeypatch.setattr(shared, "get_layers_from_vllm_config", get_layers)
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["target", "draft"])])
    spec.set_attn(None, cache_config, None, None, target_groups, kernel_block_sizes=[128])
    assert spec._context_slot_mappings.dtype == torch.int32
    return spec


@pytest.mark.parametrize(
    "backend,metadata_cls", [(AscendDSABackend, AscendDSAMetadata), (AscendSFABackend, AscendSFAMetadata)]
)
@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL])
def test_sparse_mla_metadata_bypasses_fia_update(monkeypatch, backend, metadata_cls, mode):
    spec = initialize_attention(monkeypatch, backend)
    assert spec.attn_architecture is None
    metadata = metadata_cls.__new__(metadata_cls)
    layers = {"draft": metadata}
    parent = MagicMock(return_value=layers)
    update = MagicMock(side_effect=AssertionError("sparse metadata must bypass FIA updates"))
    spec.input_buffers = SimpleNamespace(positions=torch.arange(5))
    spec.use_dcp = False
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent)
    monkeypatch.setattr(spec, "_update_draft_attn_metadata", update)
    result = spec._build_attn_metadata(
        num_reqs=1,
        batch_desc=SimpleNamespace(cg_mode=mode, num_reqs=1, num_tokens=5),
        query_start_loc_np=np.array([0, 5], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor([5]),
        step=5,
    )
    assert result is layers
    parent.assert_called_once()
    update.assert_not_called()
    if mode == CUDAGraphMode.FULL:
        assert spec.draft_graph_replay_metadata is None


@pytest.mark.parametrize("wrapped,materialized", [(False, False), (True, True)])
def test_shared_loader_preserves_mla_capture(monkeypatch, wrapped, materialized):
    spec, target = make_speculator(), make_target(materialized)
    config = spec.draft_model_config.hf_config
    draft = make_draft(config)
    draft.post_process = MagicMock()
    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", lambda *args: draft)
    outer = SimpleNamespace(get_language_model=lambda: target) if wrapped else target
    assert spec.load_draft_model(outer, set()) is draft
    assert target.model.dspark_aux_capture_materialized is materialized


def test_mla_rejects_target_without_aux_capture():
    target = make_target()
    del target.model.dspark_aux_capture_materialized
    draft = make_draft(make_speculator().draft_model_config.hf_config)
    with pytest.raises(ValueError, match="supporting DSpark auxiliary capture"):
        draft.configure_target_aux_hidden_capture(target)


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_layer_ids", []),
        ("target_layer_ids", [0, 0]),
        ("target_layer_ids", [-1, 2]),
        ("target_layer_ids", [0, 9]),
        ("target_layer_ids", [1, 2]),
        ("target_hidden_size", 8),
    ],
)
def test_shared_loader_rejects_invalid_aux_contract(monkeypatch, field, value):
    spec = make_speculator()
    config = spec.draft_model_config.hf_config
    setattr(config, field, value)
    draft = make_draft(config)
    draft.post_process = MagicMock()
    monkeypatch.setattr(DSparkSpeculator, "load_draft_model", lambda *args: draft)
    with pytest.raises(ValueError, match="incompatible"):
        spec.load_draft_model(make_target(), set())


@pytest.mark.parametrize("layer_idx", [1, 2, 3])
@pytest.mark.parametrize("has_residual", [False, True])
def test_raw_prefix_capture_does_not_add_attnres_bank(layer_idx, has_residual):
    state = torch.arange(8).view(2, 4)
    residual = torch.ones(2, 3, 4) if has_residual else None
    target = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    torch.nn.Module.__init__(target)
    target.config = SimpleNamespace(attn_res_block_size=2)
    target.aux_hidden_state_layers = (1, 3)

    # Isolate allocation while retaining the original raw-prefix/bank checks.
    # Native snapshot ownership is exercised without this fixture below.
    with patch.object(torch.Tensor, "clone", new=lambda value: value):
        captured = target._maybe_add_hidden_state([], layer_idx, state, residual)
    if layer_idx in target.aux_hidden_state_layers:
        assert len(captured) == 1
        assert captured[0] is state
        assert captured[0].ndim == 2
    else:
        assert captured == []
    if residual is not None:
        torch.testing.assert_close(residual, torch.ones(2, 3, 4))


def test_raw_prefix_capture_preserves_the_native_snapshot():
    target = AscendKimiLinearModel.__new__(AscendKimiLinearModel)
    torch.nn.Module.__init__(target)
    target.config = SimpleNamespace(attn_res_block_size=2)
    target.aux_hidden_state_layers = (1,)
    state = torch.arange(8).view(2, 4)
    expected = state.clone()
    captured = target._maybe_add_hidden_state([], 1, state, torch.ones(2, 3, 4))
    assert len(captured) == 1
    torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)
    assert captured[0] is not state
    state.add_(100)
    torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)


def test_padded_mla_query_lengths_are_nested():
    spec = make_speculator()
    metadata = {"draft.0": SimpleNamespace(decode=make_query_metadata([5, 5]))}
    spec._update_draft_attn_metadata(metadata, 2)
    assert metadata["draft.0"].decode.actual_seq_lengths_q == [5, 10]
    assert not hasattr(metadata["draft.0"], "actual_seq_lengths_q")


@pytest.mark.parametrize("architecture", [None, "GQA", "MLA"])
def test_empty_metadata_is_a_noop(architecture):
    spec = make_speculator()
    spec.attn_architecture = architecture
    metadata: dict[str, SimpleNamespace] = {}
    spec._update_draft_attn_metadata(metadata, 1)
    assert metadata == {}


@pytest.mark.parametrize("architecture", [None, "GQA", "MLA"])
@pytest.mark.parametrize("fail", [False, True])
def test_capture_delegates_and_restores_contexts(monkeypatch, architecture, fail):
    manager = graph.DFlashAclGraphManager.__new__(graph.DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(attn_architecture=architecture)
    events = []

    @contextmanager
    def context(name):
        events.append(f"enter {name}")
        try:
            yield
        finally:
            events.append(f"exit {name}")

    monkeypatch.setattr(graph, "communicator_switch", lambda: context("communicator"))

    def model_context(speculator, is_prefill):
        assert speculator is manager.speculator
        assert is_prefill is False
        return context("model")

    monkeypatch.setattr(graph, "model_capture_wrapper", model_context)
    forward_args: tuple[Any, ...] = (
        MagicMock(),
        SimpleNamespace(positions=torch.arange(20)),
        object(),
        [],
        object(),
        128,
    )
    # vLLM main renamed the hook to
    # ``prepare_forward(num_reqs, attn_metadata)``.
    args = (*forward_args, False, None, "capture")
    expected_kwargs = {
        "causal": False,
        "prepare_forward": "capture",
        "progress_bar_desc": "Capturing CUDA graphs",
    }

    def capture(self, *received, **kwargs):
        assert self is manager
        assert received == forward_args
        # The Ascend wrapper forwards the trailing options as keywords.
        assert kwargs == expected_kwargs
        assert events == ["enter communicator", "enter model"]
        events.append("capture")
        if fail:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(graph.DFlashCudaGraphManager, "capture", capture)
    with pytest.raises(RuntimeError, match="capture failed") if fail else nullcontext():
        manager.capture(*args)
    assert events == ["enter communicator", "enter model", "capture", "exit model", "exit communicator"]


@pytest.mark.parametrize("use_dcp", [False, True])
def test_propose_defers_dcp_host_lengths_until_inputs_are_prepared(monkeypatch, use_dcp):
    spec = make_speculator()
    spec.use_dcp = use_dcp
    spec.max_num_reqs = 4
    spec.max_num_tokens = 20
    input_batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.array([True, True, True, True]))
    prepare = MagicMock()
    monkeypatch.setattr(spec, "_prepare_draft_dcp_metadata_inputs", prepare)
    monkeypatch.setattr(DSparkSpeculator, "propose", lambda self, *args, **kwargs: "draft")
    result = spec.propose(input_batch, None, None, None, None, None, None, None, None, None, None)

    assert result == "draft"
    prepare.assert_not_called()


@pytest.mark.parametrize("architecture", [None, "GQA", "MLA"])
def test_replay_metadata_preserves_architecture_behavior(monkeypatch, architecture):
    spec = make_speculator()
    spec.arange_np = np.arange(3, dtype=np.int32)
    spec.attn_architecture = architecture
    spec.input_batch = SimpleNamespace(num_reqs=1, is_prefilling_np=np.array([True, True]))
    spec._num_draft_reqs = 1
    spec._group_causal = {0: False}
    query_metadata = make_query_metadata([5, 5])
    metadata = {"draft": SimpleNamespace(decode=query_metadata) if architecture == "MLA" else query_metadata}
    builder = MagicMock(return_value=metadata)
    # Keep the real uniform builder so it dispatches to Ascend's new hook.
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", builder)
    update = MagicMock(wraps=spec._update_draft_attn_metadata)
    monkeypatch.setattr(spec, "_update_draft_attn_metadata", update)
    captured: dict[str, Any] = {}

    @contextmanager
    def factory(
        positions, pad, seq_lens_cpu=None, *, attn_state=None, parallel_config=None, transform_model_metadata=None
    ):
        assert transform_model_metadata is None
        if architecture == "MLA":
            assert seq_lens_cpu.tolist() == [5, 0]
        else:
            assert seq_lens_cpu is None
        assert parallel_config is spec.vllm_config.parallel_config
        captured.update(pad=pad, attn_state=attn_state)
        yield

    monkeypatch.setattr(shared, "build_attn_metadata_factory", factory)
    result = spec._build_uniform_attn_metadata(
        batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=10, num_reqs=2),
        num_reqs=1,
        num_query_per_req=5,
        seq_lens_cpu_upper_bound=torch.tensor([128]),
        step=5,
        causal=spec._group_causal,
    )
    assert result is metadata
    assert captured["pad"] == 10
    assert captured["attn_state"] == AscendAttentionState.ChunkedPrefill
    builder.assert_called_once()
    if architecture in ("GQA", "MLA"):
        assert spec.draft_graph_replay_metadata is metadata
        assert query_metadata.actual_seq_lengths_q == [5, 10]
        update.assert_called_once_with(metadata, 2)
    else:
        assert spec.draft_graph_replay_metadata is None
        assert query_metadata.actual_seq_lengths_q == [5, 5]
        update.assert_not_called()
    kwargs = builder.call_args.kwargs
    assert kwargs["num_reqs"] == 1
    assert kwargs["batch_desc"].num_reqs == 2
    assert kwargs["batch_desc"].num_tokens == 10
    assert kwargs["query_start_loc_np"].tolist() == [0, 5]
    assert kwargs["step"] == 5
    assert kwargs["causal"] == {0: False}
    assert spec.input_batch.is_prefilling_np.tolist() == [True, True]


@pytest.mark.parametrize("missing", [False, True])
def test_missing_target_aux_layers_reports_incompatibility(missing):
    target = make_target()
    if missing:
        del target.model.aux_hidden_state_layers
    else:
        target.model.aux_hidden_state_layers = None
    with pytest.raises(ValueError, match="incompatible"):
        make_draft(make_speculator().draft_model_config.hf_config).configure_target_aux_hidden_capture(target)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("attn_state", [None, AscendAttentionState.ChunkedPrefill])
def test_metadata_factory_applies_configured_state(monkeypatch, fail, attn_state):
    module = attn_utils._BUILD_ATTN_METADATA_MODULE
    original = module.build_attn_metadata
    builder = MagicMock()
    flags = torch.tensor([True, False])
    monkeypatch.setattr(attn_utils, "build_attn_metadata", builder)
    with (
        pytest.raises(RuntimeError, match="build failed") if fail else nullcontext(),
        attn_utils.build_attn_metadata_wrapper(),
        attn_utils.build_attn_metadata_factory(torch.arange(10), 6, flags, attn_state=attn_state),
    ):
        module.build_attn_metadata(num_tokens=6, attn_state=AscendAttentionState.DecodeOnly)
        if fail:
            raise RuntimeError("build failed")
    assert module.build_attn_metadata is original
    assert builder.call_args.kwargs["is_prefilling"] is flags
    assert builder.call_args.kwargs["attn_state"] is attn_state
    torch.testing.assert_close(builder.call_args.kwargs["positions"], torch.arange(6))


@pytest.mark.parametrize("architecture", ["GQA", "MLA"])
@pytest.mark.parametrize("fail", [False, True])
def test_query_builder_overrides_and_restores_target_context(monkeypatch, architecture, fail):
    spec = make_speculator()
    spec.arange_np = np.arange(3, dtype=np.int32)
    spec.attn_architecture = architecture
    module = attn_utils._BUILD_ATTN_METADATA_MODULE
    original = module.build_attn_metadata
    flags = torch.tensor([True, True])
    captured = []

    def build(**kwargs):
        captured.append(kwargs)
        if fail and kwargs["attn_state"] == AscendAttentionState.ChunkedPrefill:
            raise RuntimeError("query failed")
        query = make_query_metadata([5, 5])
        metadata = SimpleNamespace(decode=query) if architecture == "MLA" else query
        metadata.attn_state = kwargs["attn_state"]
        return {"draft": metadata}

    draft_flags = torch.zeros(2, dtype=torch.bool)

    def parent(self, **kwargs):
        return module.build_attn_metadata(attn_state=None, is_prefilling=draft_flags)

    spec.input_batch = SimpleNamespace(num_reqs=1)
    spec._num_draft_reqs = 1
    spec._group_causal = {}
    monkeypatch.setattr(attn_utils, "build_attn_metadata", build)
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent)
    with (
        attn_utils.build_attn_metadata_wrapper(),
        attn_utils.build_attn_metadata_factory(torch.arange(20), 20, flags, attn_state=AscendAttentionState.DecodeOnly),
    ):
        outer = module.build_attn_metadata
        with pytest.raises(RuntimeError, match="query failed") if fail else nullcontext():
            result = spec._build_uniform_attn_metadata(
                batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=10, num_reqs=2),
                num_reqs=1,
                num_query_per_req=5,
                seq_lens_cpu_upper_bound=torch.tensor([5]),
                step=5,
                causal=spec._group_causal,
            )
            metadata = result["draft"]
            query = metadata.decode if architecture == "MLA" else metadata
            assert query.actual_seq_lengths_q == [5, 10]
            assert metadata.attn_state == AscendAttentionState.ChunkedPrefill
        assert module.build_attn_metadata is outer
        module.build_attn_metadata(attn_state=AscendAttentionState.DecodeOnly)
    assert module.build_attn_metadata is original
    assert captured[0]["is_prefilling"] is draft_flags
    assert not draft_flags.any()
    assert captured[0]["attn_state"] == AscendAttentionState.ChunkedPrefill
    torch.testing.assert_close(captured[0]["positions"], torch.arange(10))
    assert captured[1]["is_prefilling"] is flags
    assert captured[1]["attn_state"] == AscendAttentionState.DecodeOnly
