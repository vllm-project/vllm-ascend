# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
import torch_npu
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

from vllm_ascend.compilation import fia_graph_replay
from vllm_ascend.worker.v2 import aclgraph_utils


def make_task(block_table, name):
    return SimpleNamespace(
        operation=torch_npu.npu_fused_infer_attention_score.out,
        kwargs={
            "block_table": block_table,
            "actual_seq_lengths_kv": [1, 1],
            "query": torch.empty((2, 16, 128), dtype=torch.bfloat16),
            "out": [torch.empty((2, 16, 128), dtype=torch.bfloat16)],
            "input_layout": "TND",
            "sparse_mode": 0,
        },
        provider=SimpleNamespace(layer_name=name),
        event=object(),
    )


def test_replay_shares_one_device_length_buffer(monkeypatch):
    native = MagicMock(ARGS_CAPACITY=4096)
    monkeypatch.setattr(fia_graph_replay, "_native", native)
    table = torch.zeros((2, 4), dtype=torch.int32)
    tasks = [make_task(table, name) for name in ("first", "second")]

    replay = fia_graph_replay.FIAReplay.bind(42, tasks)
    assert replay is not None
    native.bind_lengths.assert_called_once_with(
        42,
        [(task.kwargs["query"].data_ptr(), task.kwargs["out"][0].data_ptr()) for task in tasks],
        table.data_ptr(),
        [1, 1],
        replay.lengths.data_ptr(),
        replay.launch_args.data_ptr(),
        replay.launch_args.shape[1],
    )

    metadata = SimpleNamespace(
        block_tables=table, seq_lens_gpu=torch.tensor([129, 0], dtype=torch.int32), max_query_len=1
    )
    length_pointer = replay.lengths.data_ptr()
    replay.prepare({"first": metadata})
    metadata.seq_lens_gpu[0] += 1
    replay.prepare({"first": metadata})
    assert replay.lengths.tolist() == [130, 0]
    assert replay.lengths.dtype == torch.int64
    assert replay.lengths.data_ptr() == length_pointer

    metadata.block_tables = table.clone()
    with pytest.raises(RuntimeError, match="captured single-token batch shape"):
        replay.prepare({"first": metadata})


def test_rebind_leaves_different_block_tables_on_original_update_path(monkeypatch):
    native = MagicMock(ARGS_CAPACITY=4096)
    monkeypatch.setattr(fia_graph_replay, "_native", native)
    table = torch.zeros((2, 4), dtype=torch.int32)
    tasks = [make_task(table, "first"), make_task(table.clone(), "second")]

    assert fia_graph_replay.FIAReplay.bind(42, tasks) is None
    native.bind_lengths.assert_not_called()


def test_rebind_leaves_unnamed_provider_on_original_update_path(monkeypatch):
    native = MagicMock(ARGS_CAPACITY=4096)
    monkeypatch.setattr(fia_graph_replay, "_native", native)
    task = make_task(torch.zeros((2, 4), dtype=torch.int32), None)
    task.provider = SimpleNamespace()

    assert fia_graph_replay.FIAReplay.bind(42, [task]) is None
    native.bind_lengths.assert_not_called()


def test_rebind_rejects_non_fia_task_before_reading_lengths(monkeypatch):
    native = MagicMock(ARGS_CAPACITY=4096)
    monkeypatch.setattr(fia_graph_replay, "_native", native)
    task = make_task(torch.zeros((2, 4), dtype=torch.int32), "first")
    task.operation = object()
    task.kwargs["actual_seq_lengths_kv"] = torch.tensor([1, 1])

    assert fia_graph_replay.FIAReplay.bind(42, [task]) is None
    native.bind_lengths.assert_not_called()


def test_capture_discards_partially_bound_graphs_before_recapture(monkeypatch):
    native = MagicMock(ARGS_CAPACITY=4096)
    native.bind_lengths.side_effect = [True, False]
    monkeypatch.setattr(fia_graph_replay, "_native", native)
    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)
    monkeypatch.setattr(torch.npu, "synchronize", MagicMock())
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.graphs = {}
    manager.breakable_cg_runner = None
    monkeypatch.setattr(aclgraph_utils, "get_ascend_device_type", lambda: aclgraph_utils.AscendDeviceType.A2)
    manager.cudagraph_mode = aclgraph_utils.CUDAGraphMode.FULL_DECODE_ONLY
    manager.decode_query_len = 1
    manager.varlen_decode = False
    manager.ubatch_runner = None
    manager.compilation_config = SimpleNamespace(max_cudagraph_capture_size=32)
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size_across_dp=1),
        speculative_config=None,
        lora_config=None,
        model_config=SimpleNamespace(
            architecture="OlmoeForCausalLM",
            dtype=torch.bfloat16,
            quantization=None,
            max_model_len=4096,
        ),
    )
    spec = AttentionSpec(block_size=128, num_kv_heads=16, head_size=128, dtype=torch.bfloat16)
    cache_group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
    cache_config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[cache_group])
    table = torch.zeros((2, 4), dtype=torch.int32)

    def make_graph(model_handle):
        graph = SimpleNamespace(fia_capture_model=model_handle, fia_replay=None, tasks=[make_task(table, "layer")])
        graph.bind_fia_replay = partial(aclgraph_utils.UpdatableGraph.bind_fia_replay, graph)
        return graph

    attempted_graphs = {1: make_graph(1), 2: make_graph(2)}
    fallback_graphs = {1: make_graph(0), 2: make_graph(0)}
    capture_modes = []

    def capture(self, *args, **kwargs):
        assert not self.graphs
        use_fia_replay = fia_graph_replay.CAPTURE_FIA_REPLAY.get()
        capture_modes.append(use_fia_replay)
        self.graphs.update(attempted_graphs if use_fia_replay else fallback_graphs)

    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "capture", capture)
    manager.capture(torch.nn.Identity(), object(), None, None, None, [[object()]], cache_config)

    assert capture_modes == [True, False]
    assert native.bind_lengths.call_count == 2
    assert attempted_graphs[1].fia_replay is not None
    assert not attempted_graphs[1].tasks
    assert manager.graphs == fallback_graphs
    assert all(graph.fia_replay is None and graph.tasks for graph in manager.graphs.values())


def test_full_graph_prepares_shared_fia_lengths_with_no_update_tasks(monkeypatch):
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.update_stream = object()
    manager.recovery_replayed_graphs = None
    attn_metadata: dict[str, object] = {}
    manager.model_runner = SimpleNamespace(model_state=SimpleNamespace(attn_metadata=attn_metadata))
    graph = MagicMock(spec=aclgraph_utils.UpdatableGraph)
    graph.tasks = []
    graph.fia_replay = MagicMock()

    desc = aclgraph_utils.BatchExecutionDescriptor(cg_mode=aclgraph_utils.CUDAGraphMode.FULL, num_tokens=1, num_reqs=1)
    manager.graphs = {desc: graph}
    calls = MagicMock()
    calls.attach_mock(graph.fia_replay.prepare, "prepare")
    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "run_fullgraph", calls.replay)

    assert manager.run_fullgraph(desc) is calls.replay.return_value
    assert calls.mock_calls == [call.prepare(attn_metadata), call.replay(desc)]


@pytest.mark.parametrize("missing", ["metadata", "block_tables", "seq_lens_gpu"])
def test_replay_requires_layer_metadata(missing):
    table = torch.zeros((2, 4), dtype=torch.int32)
    lengths = torch.tensor([129, 0])
    replay = fia_graph_replay.FIAReplay("first", table, lengths, torch.empty(1))
    metadata = SimpleNamespace(block_tables=table, seq_lens_gpu=lengths, max_query_len=1)

    if missing == "metadata":
        with pytest.raises(RuntimeError, match="Missing FIA replay metadata for layer first"):
            replay.prepare({})
    else:
        setattr(metadata, missing, None)
        with pytest.raises(RuntimeError, match="captured single-token batch shape"):
            replay.prepare({"first": metadata})
