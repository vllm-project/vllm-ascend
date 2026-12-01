# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dflash.aclgraph as aclgraph_module
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as dflash_module
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as speculator_module
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheBackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkSWACache
from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


class _BackendA:
    @staticmethod
    def get_impl_cls():
        return object


def test_flash_attn_graph_replay_uses_device_metadata_without_host_updates(monkeypatch):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        attn_backends={"draft.0": AscendFlashAttentionBackend},
        build_draft_attn_metadatas=MagicMock(side_effect=AssertionError("unexpected host metadata rebuild")),
    )
    replay = MagicMock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=24, num_reqs=3)

    assert manager.run_fullgraph(desc) is replay.return_value
    replay.assert_called_once_with(desc)
    manager.speculator.build_draft_attn_metadatas.assert_not_called()


def _speculator(**attributes):
    speculator = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    speculator.attn_architecture = None
    speculator.attn_backends = {name: AscendAttentionBackend for name in ("draft.0", "draft.2")}
    for name, value in attributes.items():
        setattr(speculator, name, value)
    return speculator


def test_set_attn_preserves_cache_group_order(monkeypatch):
    draft_config = object()
    active_context = []

    @contextmanager
    def config_context(config):
        assert config is draft_config
        active_context.append(config)
        try:
            yield
        finally:
            active_context.pop()

    def parent_set_attn(self, *_args):
        assert active_context == [draft_config]
        self._context_slot_mappings = torch.zeros(2, dtype=torch.int64)
        self.attn_groups = [[SimpleNamespace(backend=_BackendA)]]

    def get_layers(config, layer_type, names):
        assert active_context == [draft_config]
        return {name: SimpleNamespace(get_attn_backend=lambda: _BackendA) for name in names}

    monkeypatch.setattr(speculator_module, "set_current_vllm_config", config_context)
    monkeypatch.setattr(speculator_module.DSparkSpeculator, "set_attn", parent_set_attn)
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", get_layers)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: draft_config))
    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
    speculator = _speculator(vllm_config=vllm_config, draft_attn_layer_names={"draft.2", "draft.0"})
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["draft.2", "target.0", "draft.0"])])

    speculator.set_attn(None, cache, None, None, None)

    assert list(speculator.attn_backends) == ["draft.2", "draft.0"]
    assert speculator._context_slot_mappings.dtype == torch.int32
    assert active_context == []


@pytest.mark.parametrize("architecture", ["GQA", "MLA"])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_draft_metadata_matches_full_or_actual_query_shape(monkeypatch, architecture, graph_mode):
    row_count = 5 if graph_mode == CUDAGraphMode.FULL else 4
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[8, 16, 24, 24, 32][:row_count],
        seq_lens_list=[10, 20, 30, 0, 0][:row_count],
        seq_lens=torch.tensor([10, 20, 30, 0, 0][:row_count], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([10, 20, 30, 0, 0][:row_count], dtype=torch.int32),
        block_tables=torch.arange(row_count * 2, dtype=torch.int32).reshape(row_count, 2),
        block_table=torch.arange(row_count * 2, dtype=torch.int32).reshape(row_count, 2),
    )
    layer_metadata = SimpleNamespace(decode=metadata) if architecture == "MLA" else metadata
    parent_build = MagicMock(return_value={"draft.0": layer_metadata})
    metadata_factory = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", metadata_factory)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))

    speculator = _speculator(
        attn_architecture=architecture,
        attn_backends={"draft.0": AscendMLABackend if architecture == "MLA" else AscendAttentionBackend},
        num_query_per_req=8,
        arange_np=np.arange(5, dtype=np.int32),
        input_buffers=SimpleNamespace(positions=object()),
        vllm_config=SimpleNamespace(parallel_config=object()),
    )
    speculator._prepare_draft_dcp_metadata_inputs = MagicMock(return_value=(None, torch.zeros(4, dtype=torch.bool)))
    batch_desc = BatchExecutionDescriptor(cg_mode=graph_mode, num_tokens=32, num_reqs=4)

    result = speculator._build_uniform_attn_metadata(
        batch_desc=batch_desc,
        num_reqs=3,
        num_query_per_req=8,
        seq_lens_cpu_upper_bound=torch.tensor([8, 8, 8]),
        step=8,
    )

    assert result == {"draft.0": layer_metadata}
    assert parent_build.call_args.kwargs["batch_desc"] is batch_desc
    np.testing.assert_array_equal(parent_build.call_args.kwargs["query_start_loc_np"], [0, 8, 16, 24])
    assert metadata_factory.call_args.args[1] == (32 if graph_mode == CUDAGraphMode.FULL else 24)
    assert metadata.actual_seq_lengths_q == ([8, 16, 24, 32] if graph_mode == CUDAGraphMode.FULL else [8, 16, 24, 24])
    expected_rows = row_count if architecture == "MLA" else 4
    assert metadata.seq_lens_list == [10, 20, 30, 0, 0][:expected_rows]
    torch.testing.assert_close(metadata.seq_lens, torch.tensor(metadata.seq_lens_list, dtype=torch.int32))
    table = metadata.block_table if architecture == "MLA" else metadata.block_tables
    torch.testing.assert_close(table, torch.arange(expected_rows * 2, dtype=torch.int32).reshape(expected_rows, 2))


def test_sfa_draft_metadata_passes_through_upstream(monkeypatch):
    metadata = {"draft.0": object()}
    parent_build = MagicMock(return_value=metadata)
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", MagicMock(side_effect=AssertionError))
    speculator = _speculator(attn_architecture="SFA", arange_np=np.arange(5, dtype=np.int32))
    batch_desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=32, num_reqs=4)

    result = speculator._build_uniform_attn_metadata(
        batch_desc=batch_desc,
        num_reqs=3,
        num_query_per_req=8,
        seq_lens_cpu_upper_bound=torch.tensor([8, 8, 8]),
        step=8,
    )

    assert result is metadata
    assert parent_build.call_args.kwargs["batch_desc"] is batch_desc


def _v41_dspark_draft_backend():
    cache = DeepseekV41DSparkSWACache.__new__(DeepseekV41DSparkSWACache)
    return cache.get_attn_backend()


@pytest.mark.parametrize(
    "graph_mode,backends,expected_proposal_builds",
    [
        (CUDAGraphMode.FULL, (_v41_dspark_draft_backend(),), 0),
        (CUDAGraphMode.NONE, (DeepseekV41CacheBackend,), 1),
        (CUDAGraphMode.PIECEWISE, (DeepseekV41CacheBackend,), 1),
        (CUDAGraphMode.FULL, (AscendAttentionBackend,), 1),
        (CUDAGraphMode.FULL, (DeepseekV41CacheBackend, AscendAttentionBackend), 1),
        (CUDAGraphMode.FULL, (), 1),
    ],
)
def test_dspark_full_replay_builds_v41_metadata_once(monkeypatch, graph_mode, backends, expected_proposal_builds):
    metadata = {"draft.0": object()}
    parent_build = MagicMock(return_value=metadata)
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(aclgraph_module, "use_updatable_graph", lambda _backend: False)
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager._graph_replay = MagicMock(return_value=object())
    seq_lens = torch.tensor([20, 30, 40])
    speculator = _speculator(
        query_cudagraph_manager=manager,
        attn_backends={f"draft.{i}": backend for i, backend in enumerate(backends)},
        num_query_per_req=8,
        arange_np=np.arange(5, dtype=np.int32),
        input_batch=SimpleNamespace(num_reqs=3, seq_lens_cpu_upper_bound=seq_lens),
        input_buffers=SimpleNamespace(positions=object()),
        vllm_config=SimpleNamespace(parallel_config=object()),
        use_dcp=False,
        _group_causal=False,
    )
    manager.speculator = speculator
    desc = BatchExecutionDescriptor(cg_mode=graph_mode, num_tokens=32, num_reqs=4)

    with dflash_module.draft_metadata_request_count(speculator, 3):
        result = speculator._build_uniform_attn_metadata(desc, 3, 8, seq_lens, step=8, causal=False)
        assert result is (metadata if expected_proposal_builds else None)
        assert parent_build.call_count == expected_proposal_builds
        if graph_mode == CUDAGraphMode.FULL and backends:
            assert manager.run_fullgraph(desc) is manager._graph_replay.return_value
            manager._graph_replay.assert_called_once_with(desc, backends[0], 32, [metadata])
            assert parent_build.call_count == expected_proposal_builds + 1
            replay_inputs = parent_build.call_args.kwargs
            assert replay_inputs["batch_desc"].num_reqs == 4
            assert replay_inputs["batch_desc"].num_tokens == 32
            assert replay_inputs["num_reqs"] == 3
            assert replay_inputs["seq_lens_cpu_upper_bound"] is seq_lens
            assert not replay_inputs["causal"]
            np.testing.assert_array_equal(replay_inputs["query_start_loc_np"], [0, 8, 16, 24])

    assert speculator._build_uniform_attn_metadata(desc, 3, 8, seq_lens, step=8) is metadata


@pytest.mark.parametrize("query_count,num_reqs_padded", [(1, 1), (7, 4)])
def test_update_draft_metadata_refreshes_all_padded_query_lengths(query_count, num_reqs_padded):
    speculator = _speculator(num_query_per_req=query_count)
    metadata = {
        name: SimpleNamespace(
            actual_seq_lengths_q=[query_count],
            seq_lens_list=list(range(num_reqs_padded)),
            seq_lens=torch.arange(num_reqs_padded, dtype=torch.int32),
            seq_lens_cpu=torch.arange(num_reqs_padded, dtype=torch.int32),
            block_tables=None,
        )
        for name in ("draft.2", "draft.0")
    }
    original_lengths = {name: value.seq_lens.clone() for name, value in metadata.items()}

    assert speculator._update_draft_attn_metadata(metadata, num_reqs_padded) is metadata
    for name, value in metadata.items():
        assert value.actual_seq_lengths_q == [query_count * (i + 1) for i in range(num_reqs_padded)]
        torch.testing.assert_close(value.seq_lens, original_lengths[name])
        torch.testing.assert_close(value.seq_lens_cpu, original_lengths[name])
        assert value.seq_lens_list == original_lengths[name].tolist()
        assert value.block_tables is None


def test_replay_installs_forward_context_before_accessing_extra_ctx(monkeypatch):
    class _ContextProxy:
        active = False

        def __getattr__(self, name):
            if not self.active:
                raise AssertionError("forward context accessed before installation")
            return self.__dict__.get(name, False)

        def __setattr__(self, name, value):
            if name != "active" and not self.active:
                raise AssertionError("forward context accessed before installation")
            object.__setattr__(self, name, value)

    proxy = _ContextProxy()

    @contextmanager
    def _set_forward_context(*args, **kwargs):
        counts = kwargs["num_tokens_across_dp"]
        assert counts.device.type == "cpu"
        assert counts.tolist() == [7]
        proxy.active = True
        try:
            yield
        finally:
            proxy.active = False

    speculator = SimpleNamespace(
        num_query_per_req=7,
        input_batch=SimpleNamespace(seq_lens_cpu_upper_bound=object()),
        build_draft_attn_metadatas=lambda *args: {"draft.0": object()},
        attn_backends={"draft.0": _BackendA},
        dp_size=1,
        model_state=SimpleNamespace(attn_metadata={}),
        speculative_config=object(),
    )
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = speculator
    manager.update_stream = SimpleNamespace(wait_stream=lambda stream: None)
    manager.device = torch.device("cpu")
    manager.vllm_config = object()

    monkeypatch.setattr(aclgraph_module, "_EXTRA_CTX", proxy)
    monkeypatch.setattr(aclgraph_module, "set_forward_context", _set_forward_context)
    monkeypatch.setattr(aclgraph_module, "get_forward_context", lambda: object())
    monkeypatch.setattr(aclgraph_module, "update_full_graph_params", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", lambda self, desc: "replayed")

    desc = SimpleNamespace(num_tokens=7, num_reqs=1, cg_mode=object())
    assert manager.run_fullgraph(desc) == "replayed"
    assert proxy.active is False


@pytest.mark.parametrize("module", [speculator_module, dflash_module], ids=["dspark", "dflash"])
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_draft_graph_manager_binds_speculator_and_update_stream(monkeypatch, module, enforce_eager):
    cls = module.AscendDSparkSpeculator if module is speculator_module else module.AscendDFlashSpeculator
    parent = DSparkSpeculator if module is speculator_module else dflash_module.DFlashSpeculator
    speculator = cls.__new__(cls)
    speculator.pcp_manager = None
    speculator.speculative_config = SimpleNamespace(enforce_eager=enforce_eager)
    speculator.update_stream = object()
    modes = []

    def init_manager(self, mode):
        modes.append(mode)
        self.query_cudagraph_manager = SimpleNamespace()

    monkeypatch.setattr(parent, "init_cudagraph_manager", init_manager)
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)

    assert modes == [CUDAGraphMode.NONE if enforce_eager else CUDAGraphMode.FULL_DECODE_ONLY]
    assert speculator.query_cudagraph_manager.speculator is speculator
    assert speculator.query_cudagraph_manager.update_stream is speculator.update_stream


@pytest.mark.parametrize("mode", [VocabParallelMode.STANDARD, VocabParallelMode.PCP_X_TP])
@pytest.mark.parametrize("instance_override", [False, True])
@pytest.mark.parametrize("capture_fails", [False, True])
def test_dspark_owner_graph_capture_restores_draft_logits(monkeypatch, mode, instance_override, capture_fails):
    class DraftModel(torch.nn.Module):
        def compute_draft_logits(self):
            return "default"

        def compute_pcp_owner_draft_logits(self):
            return "owner"

    model = DraftModel()
    model.lm_head = SimpleNamespace(parallel_mode=mode)
    if instance_override:
        model.compute_draft_logits = lambda: "wrapped"
    original_logits = model.compute_draft_logits
    expected_logits = original_logits()
    captured = []

    def capture_default(self):
        captured.append(self.model.compute_draft_logits())

    def capture_owner(*args, **kwargs):
        captured.append(model.compute_draft_logits())
        if capture_fails:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(DSparkSpeculator, "capture", capture_default)
    speculator = _speculator(
        model=model,
        _owner_graph_manager=SimpleNamespace(capture=capture_owner),
        input_buffers=object(),
        block_tables=object(),
        attn_groups=[],
        kv_cache_config=object(),
        max_model_len=128,
        _group_causal=False,
    )
    with pytest.raises(RuntimeError, match="capture failed") if capture_fails else nullcontext():
        speculator.capture()

    assert captured == [expected_logits, "owner" if mode is VocabParallelMode.PCP_X_TP else expected_logits]
    assert model.compute_draft_logits == original_logits
    assert ("compute_draft_logits" in vars(model)) == instance_override


def test_owner_graph_uses_global_context_and_local_attention_shape(monkeypatch):
    speculator = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    speculator.max_num_reqs = 32
    speculator._owner_pcp_size = 4
    speculator.supports_decode_metadata_update = True
    speculator._update_draft_decode_metadata = MagicMock()
    prepare_context = MagicMock()
    monkeypatch.setattr(DSparkSpeculator, "_prepare_graph_forward", prepare_context)

    metadata = {"draft.0": object()}
    speculator._prepare_owner_graph_forward(8, metadata)

    prepare_context.assert_called_once_with(32, None)
    speculator._update_draft_decode_metadata.assert_called_once_with(metadata, 8)


@pytest.mark.parametrize("needs_capture", [False, True])
def test_dflash_graph_params_use_actual_captured_token_sizes(monkeypatch, needs_capture):
    def initialize(self, *args):
        sizes = (21, 14, 21) if needs_capture else ()
        self._capture_descs = {CUDAGraphMode.FULL: [SimpleNamespace(num_tokens=size) for size in sizes]}

    monkeypatch.setattr(DFlashCudaGraphManager, "__init__", initialize)
    monkeypatch.setattr(DFlashCudaGraphManager, "needs_capture", lambda self: needs_capture)
    set_params = MagicMock()
    monkeypatch.setattr(aclgraph_module, "set_draft_graph_params", set_params)

    manager = DFlashAclGraphManager(object(), torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, {7: 3})

    assert manager.capture_sizes == ([14, 21] if needs_capture else [])
    if needs_capture:
        set_params.assert_called_once_with([14, 21])
    else:
        set_params.assert_not_called()


def test_dflash_updatable_replay_resolves_current_metadata_before_replay(monkeypatch):
    events = []
    metadata, tasks, result, stream = object(), object(), object(), object()
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=14, num_reqs=2)
    graph = MagicMock(spec=UpdatableGraph)
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        attn_backends={"draft.0": _BackendA},
        input_batch=SimpleNamespace(seq_lens_cpu_upper_bound=torch.tensor([8])),
        build_draft_attn_metadatas=MagicMock(return_value=[metadata]),
    )
    manager.graphs = {desc: graph}
    manager.update_stream = SimpleNamespace(wait_stream=lambda current: events.append(("wait", current)))
    monkeypatch.setattr(aclgraph_module, "use_updatable_graph", lambda backend: True)
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    context_source = MagicMock(return_value=metadata)
    monkeypatch.setattr(aclgraph_module, "ContextSource", context_source)

    def replay(self, batch_desc):
        assert batch_desc is desc
        events.append(("replay", desc))
        return result

    def resolve_tasks(source):
        events.append(("resolve", source))
        return tasks

    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    graph.resolve_tasks.side_effect = resolve_tasks
    graph.update.side_effect = lambda update_stream, resolved: events.append(("update", resolved))
    assert manager.run_fullgraph(desc) is result
    assert events == [("resolve", metadata), ("wait", stream), ("replay", desc), ("update", tasks)]
    context_source.assert_called_once_with(metadata)
    graph.update.assert_called_once_with(manager.update_stream, tasks)
    manager.speculator.build_draft_attn_metadatas.assert_called_once_with(
        2, manager.speculator.input_batch.seq_lens_cpu_upper_bound
    )
