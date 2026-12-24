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

import vllm_ascend.attention.mla_v1 as mla
import vllm_ascend.worker.v2.spec_decode.dflash.aclgraph as aclgraph_module
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as dflash_module
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as speculator_module
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


class _BackendA:
    @staticmethod
    def get_impl_cls():
        return object


def test_ling_draft_capture_plan_has_exact_batches_and_preserves_target():
    target = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=list(range(6, 97, 6)), max_cudagraph_capture_size=96
        ),
    )
    draft = aclgraph_module._ling_draft_graph_config(target, query_len=5)
    assert draft.compilation_config.cudagraph_capture_sizes == list(range(5, 81, 5))
    assert draft.compilation_config.max_cudagraph_capture_size == 80
    assert target.compilation_config.cudagraph_capture_sizes == list(range(6, 97, 6))
    assert target.compilation_config.max_cudagraph_capture_size == 96


def test_ling_graph_rejects_eager_misses_and_clears_previous_metadata():
    speculator = _speculator(query_cudagraph_manager=SimpleNamespace(ling_draft_replays=0))
    with pytest.raises(RuntimeError, match="draft graph miss"), speculator._require_ling_draft_replay():
        speculator._ling_step_metadata = {"stale": object()}
        speculator._generate_draft(3, 15, None, None, None)
    assert not speculator._ling_replay_required
    assert speculator._ling_step_metadata is None
    with (
        pytest.raises(RuntimeError, match="one successful draft graph replay"),
        speculator._require_ling_draft_replay(),
    ):
        pass


def test_ling_draft_counts_only_complete_live_replays(monkeypatch):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager._ling_draft_graph = True
    manager.ling_draft_replays = 0
    manager._ling_seen_sizes = set()
    metadata = {"draft.0": SimpleNamespace(decode=SimpleNamespace(graph_window_size=2053))}
    speculator = _speculator(
        attn_backends={"draft.0": _BackendA},
        input_batch=SimpleNamespace(num_reqs=3, seq_lens_cpu_upper_bound=None),
        query_cudagraph_manager=manager,
    )
    manager.speculator = speculator
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=15, num_reqs=3)
    params = SimpleNamespace(attn_params={15: [object()]}, handles={15: [object()]}, events={15: [object()]})
    monkeypatch.setattr(aclgraph_module, "get_draft_graph_params", lambda: params)
    manager._graph_replay = MagicMock(side_effect=RuntimeError("FIA failed"))
    with pytest.raises(RuntimeError, match="FIA failed"), speculator._require_ling_draft_replay():
        speculator._ling_step_metadata = metadata
        manager.run_fullgraph(desc)
    assert manager.ling_draft_replays == 0
    manager._graph_replay.side_effect = None
    with speculator._require_ling_draft_replay():
        speculator._ling_step_metadata = metadata
        manager.run_fullgraph(desc)
    assert manager.ling_draft_replays == 1
    assert manager._ling_seen_sizes == {15}
    params.events[15].clear()
    with pytest.raises(RuntimeError, match="registration mismatch"), speculator._require_ling_draft_replay():
        speculator._ling_step_metadata = metadata
        manager.run_fullgraph(desc)
    assert manager.ling_draft_replays == 1
    assert manager._graph_replay.call_count == 2


def test_ling_draft_fia_updates_lengths_but_retains_captured_dense_kv(monkeypatch):
    dense = torch.arange(34).reshape(2, 17)
    cached_args = (
        None,
        None,
        None,
        None,
        8,
        1,
        "TND_NTD",
        None,
        0,
        1.0,
        dense,
        128,
        [5, 5],
        [5, 10],
        None,
        None,
        None,
        None,
    )
    event = MagicMock()
    params = SimpleNamespace(
        attn_params={10: [cached_args]}, handles={10: [object()]}, events={10: [event]}, workspaces={}
    )
    live = SimpleNamespace(
        block_table=torch.full((2, 8192), 42),
        seq_lens_list=[1_048_576, 123],
        actual_seq_lengths_q=[5, 10],
        graph_window_size=2053,
    )
    metadata = {"draft.0": SimpleNamespace(decode=live)}
    fia = MagicMock()
    monkeypatch.setattr(mla, "_EXTRA_CTX", SimpleNamespace(is_draft_model=True, is_draft_model_prefill=False))
    monkeypatch.setattr(mla, "get_draft_graph_params", lambda: params)
    monkeypatch.setattr(mla.torch_npu, "npu_fused_infer_attention_score_v2", fia)
    npu = MagicMock()
    npu.stream.return_value = nullcontext()
    monkeypatch.setattr(mla.torch, "npu", npu)
    stream = object()
    mla.AscendMLAImpl.update_graph_params(stream, None, 10, draft_attn_metadatas=[metadata])
    kwargs = fia.out.call_args.kwargs
    assert kwargs["actual_seq_kvlen"] == [2053, 123]
    assert kwargs["actual_seq_qlen"] == [5, 10]
    assert kwargs["block_table"] is dense
    assert kwargs["sparse_mode"] == 0 and kwargs["atten_mask"] is None
    assert live.seq_lens_list == [1_048_576, 123]
    event.record.assert_called_once_with(stream)


def test_flash_attn_graph_replay_uses_device_metadata_without_host_updates(monkeypatch):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        attn_backends={f"draft.{i}": AscendFlashAttentionBackend for i in range(6)},
        build_draft_attn_metadatas=MagicMock(side_effect=AssertionError("unexpected host metadata rebuild")),
    )
    replay = MagicMock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=24, num_reqs=3)

    assert manager.run_fullgraph(desc) is replay.return_value
    replay.assert_called_once_with(desc)
    manager.speculator.build_draft_attn_metadatas.assert_not_called()


def test_ling_device_tiling_replays_without_fia_tasks(monkeypatch):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager._ling_draft_graph = True
    manager.ling_draft_replays = 0
    manager._ling_seen_sizes = set()
    metadata = {"draft.0": SimpleNamespace(decode=SimpleNamespace(graph_window_size=2053, sparse_indices=object()))}
    speculator = _speculator(
        attn_backends={"draft.0": _BackendA},
        input_batch=SimpleNamespace(num_reqs=3, seq_lens_cpu_upper_bound=None),
        query_cudagraph_manager=manager,
        _ling_device_tiling=True,
    )
    manager.speculator = speculator
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=15, num_reqs=3)
    params = SimpleNamespace(attn_params={15: []}, handles={15: []}, events={15: []})
    monkeypatch.setattr(aclgraph_module, "get_draft_graph_params", lambda: params)
    replay = MagicMock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    manager._graph_replay = MagicMock(side_effect=AssertionError("unexpected FIA graph update"))

    with speculator._require_ling_draft_replay():
        speculator._ling_step_metadata = metadata
        assert manager.run_fullgraph(desc) is replay.return_value
    assert manager.ling_draft_replays == 1
    replay.assert_called_once_with(desc)


def _speculator(**attributes):
    speculator = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    speculator.attn_architecture = None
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
        self.attn_groups = [[SimpleNamespace(backend=_BackendA, get_metadata_builder=lambda _: object())]]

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
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE])
def test_draft_metadata_matches_full_or_actual_query_shape(monkeypatch, architecture, graph_mode):
    metadata = SimpleNamespace(actual_seq_lengths_q=[8, 16, 24, 24])
    layer_metadata = SimpleNamespace(decode=metadata) if architecture == "MLA" else metadata
    parent_build = MagicMock(return_value={"draft.0": layer_metadata})
    metadata_factory = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", metadata_factory)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))

    speculator = _speculator(
        attn_architecture=architecture,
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


@pytest.mark.parametrize("query_count", [1, 7, 8])
@pytest.mark.parametrize("num_reqs_padded", [1, 2, 4, 16])
def test_update_draft_metadata_refreshes_all_padded_query_lengths(query_count, num_reqs_padded):
    speculator = _speculator(num_query_per_req=query_count)
    metadata = {
        name: SimpleNamespace(actual_seq_lengths_q=[query_count], seq_lens=object()) for name in ("draft.2", "draft.0")
    }
    seq_lens = {name: value.seq_lens for name, value in metadata.items()}

    assert speculator._update_draft_attn_metadata(metadata, num_reqs_padded) is metadata
    for name, value in metadata.items():
        assert value.actual_seq_lengths_q == [query_count * (i + 1) for i in range(num_reqs_padded)]
        assert value.seq_lens is seq_lens[name]


@pytest.mark.parametrize("num_reqs_padded", [1, 2, 4, 16])
@pytest.mark.parametrize("extra_request", [False, True])
def test_gqa_full_graph_kv_extent_matches_captured_query_batch(num_reqs_padded, extra_request):
    speculator = _speculator(attn_architecture="GQA", num_query_per_req=8)
    size = num_reqs_padded + int(extra_request)
    lengths = torch.arange(1, size + 1, dtype=torch.int32)
    blocks = torch.arange(size * 4, dtype=torch.int32).reshape(size, 4)
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[8],
        seq_lens_list=lengths.tolist(),
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        seq_lens_gpu=lengths,
        block_tables=blocks,
    )

    speculator._update_draft_attn_metadata({"draft.0": metadata}, num_reqs_padded)

    assert metadata.actual_seq_lengths_q == [8 * (i + 1) for i in range(num_reqs_padded)]
    assert metadata.seq_lens_list == lengths[:num_reqs_padded].tolist()
    for name in ("seq_lens", "seq_lens_cpu", "seq_lens_gpu"):
        value = getattr(metadata, name)
        torch.testing.assert_close(value, lengths[:num_reqs_padded])
        assert value.data_ptr() == lengths.data_ptr()
    torch.testing.assert_close(metadata.block_tables, blocks[:num_reqs_padded])
    assert metadata.block_tables.data_ptr() == blocks.data_ptr()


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


@pytest.mark.parametrize("query_count", [7, 8])
def test_dispatcher_pads_uniform_draft_descriptors(query_count):
    manager = DFlashCudaGraphManager.__new__(DFlashCudaGraphManager)
    manager.compilation_config = SimpleNamespace(
        cudagraph_capture_sizes=[16, 32, 48, 64, 80, 96, 112, 128],
        max_cudagraph_capture_size=128,
    )
    manager.vllm_config = SimpleNamespace(speculative_config=None)
    manager.max_num_reqs = 16
    manager.decode_query_len = query_count
    manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    manager.varlen_decode = False
    manager.lora_capture_cases = [0]
    manager._lora_dispatch_map = {}
    manager._candidates = {}
    manager._capture_descs = {}
    manager._graphs_captured = True
    # vLLM #51700 added ubatch_runner to the cudagraph manager.
    manager.ubatch_runner = None
    manager._init_candidates()

    for num_reqs in (1, 2, 3, 4, 8, 16):
        desc = manager.dispatch(num_reqs, num_reqs * query_count, query_count, 0)
        assert desc.cg_mode == CUDAGraphMode.FULL
        assert desc.num_reqs >= num_reqs
        assert desc.num_tokens == desc.num_reqs * query_count
        assert desc.uniform_token_count == query_count


@pytest.mark.parametrize("module", [speculator_module, dflash_module], ids=["dspark", "dflash"])
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_draft_graph_manager_binds_speculator_and_update_stream(monkeypatch, module, enforce_eager):
    cls = module.AscendDSparkSpeculator if module is speculator_module else module.AscendDFlashSpeculator
    parent = DSparkSpeculator if module is speculator_module else dflash_module.DFlashSpeculator
    speculator = cls.__new__(cls)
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


@pytest.mark.parametrize("needs_capture", [False, True])
def test_dflash_graph_params_use_actual_captured_token_sizes(monkeypatch, needs_capture):
    def initialize(self, *args):
        sizes = (21, 14, 21) if needs_capture else ()
        self._capture_descs = {CUDAGraphMode.FULL: [SimpleNamespace(num_tokens=size) for size in sizes]}

    monkeypatch.setattr(DFlashCudaGraphManager, "__init__", initialize)
    monkeypatch.setattr(DFlashCudaGraphManager, "needs_capture", lambda self: needs_capture)
    set_params = MagicMock()
    monkeypatch.setattr(aclgraph_module, "set_draft_graph_params", set_params)

    manager = DFlashAclGraphManager(object(), torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, 7)

    assert manager.capture_sizes == ([14, 21] if needs_capture else [])
    if needs_capture:
        set_params.assert_called_once_with([14, 21])
    else:
        set_params.assert_not_called()


@pytest.mark.parametrize("valid_graph", [False, True])
def test_dflash_updatable_replay_resolves_current_metadata_before_replay(monkeypatch, valid_graph):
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
    manager.graphs = {desc: graph if valid_graph else object()}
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
    if not valid_graph:
        with pytest.raises(AssertionError):
            manager.run_fullgraph(desc)
        assert events == []
    else:
        graph.resolve_tasks.side_effect = resolve_tasks
        graph.update.side_effect = lambda update_stream, resolved: events.append(("update", resolved))
        assert manager.run_fullgraph(desc) is result
        assert events == [("resolve", metadata), ("wait", stream), ("replay", desc), ("update", tasks)]
        context_source.assert_called_once_with(metadata)
        graph.update.assert_called_once_with(manager.update_stream, tasks)
    manager.speculator.build_draft_attn_metadatas.assert_called_once_with(
        2, manager.speculator.input_batch.seq_lens_cpu_upper_bound
    )
