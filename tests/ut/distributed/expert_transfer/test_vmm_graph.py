# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager, LayerOffloadBinding
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertMapBuffer
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.vmm_graph import VMMGraph, supports_vmm_layers, supports_vmm_runner


def setup_graph(monkeypatch):
    graph = object.__new__(VMMGraph)
    graph.manager = manager = ExpertOffloadManager()
    manager.vmm_graph = graph
    graph.last = object()
    manager.graph_load_stream = stream = Mock()
    manager.full_pool.owners = [object(), graph.last]
    graph.stats = {rows: Counter() for rows in (6, 12, 18, 24)}
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    b = object.__new__(LayerOffloadBinding)
    b.num_slots = 48
    b.top_k = 6
    b.device = torch.device("cpu")
    b.slot_to_expert = tuple(range(24)) + tuple(range(200, 224))
    b.adapter = Mock()
    b.host_store = Mock()
    b.record_cache_stats = Mock()
    b.topk_weights_cpu = None
    b.lrc = Mock()
    b.lrc.hotness.return_value = 0.0
    b.lrc.choose_victims.side_effect = lambda _, slots, needed, count: [e for e in slots.values() if e not in needed][
        :count
    ]
    b.mapping = ExpertMapBuffer(384, b.device)
    b.observation_tokens_cpu = torch.tensor([24])
    graph.views = {b: list(b.slot_to_expert) + [-1] * 336}
    graph.copy_plans = {}
    return graph, b, stream


@pytest.mark.parametrize(
    "rows,distinct", [(6, 32), (12, 32), (12, 48), (12, 49), (12, 72), (18, 108), (24, 128), (24, 129), (24, 144)]
)
def test_dynamic_routes_use_one_stable_view(monkeypatch, rows, distinct):
    graph, b, stream = setup_graph(monkeypatch)
    writes = []

    def transfer(adapter, host, view, loads, *args, **kwargs):
        assert kwargs["stream"] is stream
        for expert, slot in loads:
            view[slot] = expert
            writes.append(expert)

    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", staticmethod(transfer))
    view = graph.views[b]
    ptr = b.mapping.device_map.data_ptr()
    for n, offset in [(distinct, 0), (17, 240), (distinct, 68), (distinct, 68)]:
        b.topk_ids_cpu = torch.arange(rows * 6) % n + offset
        b.observation_tokens_cpu[0] = rows
        previous = set(b.slot_to_expert)
        needed = set(b.topk_ids_cpu.tolist())
        writes.clear()
        graph.update(b, rows)
        assert graph.views[b] is view
        assert b.mapping.device_map.data_ptr() == ptr
        assert set(writes) == needed - previous and len(writes) == len(set(writes))
        assert list(b.slot_to_expert) == view[:48]
        mapped = b.mapping.remap(b.topk_ids_cpu).tolist()
        assert min(mapped) >= 0 and [view[i] for i in mapped] == b.topk_ids_cpu.tolist()
        assert graph.manager.full_pool.owners[1] is graph.last
        if n > 48:
            assert graph.manager.full_pool.owners[0] is None
    assert stream.synchronize.called


@pytest.mark.parametrize("distinct,expected", [(24, []), (32, [8]), (60, [12, 24])])
def test_borrow_before_resident_and_fence_once(monkeypatch, distinct, expected):
    graph, b, stream = setup_graph(monkeypatch)
    b.topk_ids_cpu = torch.arange(144) % distinct
    events: list = []

    def transfer(adapter, host, view, loads, *args, **kwargs):
        assert kwargs["stream"] is stream
        assert view is graph.views[b]
        events.append(tuple(slot for _, slot in loads))

    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", staticmethod(transfer))
    stream.synchronize.side_effect = lambda: events.append("fence")
    graph.update(b, 24)
    if expected:
        assert events.pop() == "fence"
    assert [len(batch) for batch in events] == expected
    if distinct > b.num_slots:
        assert events[0] == tuple(range(b.num_slots, distinct))
        assert all(slot < b.num_slots for slot in events[1])
    assert stream.synchronize.call_count == int(bool(expected))
    assert graph.stats[24]["h2d"] == sum(expected)


def test_admit_hot_misses_then_observe_during_dma(monkeypatch):
    graph, b, stream = setup_graph(monkeypatch)
    b.topk_ids_cpu = torch.arange(72) % 50
    b.topk_weights_cpu = torch.arange(72, dtype=torch.float32)
    b.observation_tokens_cpu[0] = 10
    events: list = []
    b.lrc.hotness.side_effect = lambda layer, expert: float(expert in (48, 49))
    b.lrc.observe.side_effect = lambda *args: events.append("observe")
    stream.synchronize.side_effect = lambda: events.append("fence")

    def transfer(adapter, host, view, loads, *args, **kwargs):
        events.append([expert for expert, _ in loads])

    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", staticmethod(transfer))
    graph.update(b, 12)
    assert events == [[46, 47], [*range(24, 46), 48, 49], "observe", "fence"]
    assert b.slot_to_expert == (*range(46), 48, 49)
    b.lrc.observe.assert_called_once_with(
        0, b.topk_ids_cpu[:60].view(10, 6).tolist(), b.topk_weights_cpu[:60].view(10, 6).tolist()
    )
    assert graph.stats[12]["h2d"] == 26
    events.clear()
    b.topk_ids_cpu = torch.tensor([48, 49, 0, 1, 2, 3] * 12)
    graph.update(b, 12)
    assert events == ["observe"]
    assert graph.stats[12]["h2d"] == 26


@pytest.mark.parametrize("fail_at", [1, 2])
def test_failed_transfer_invalidates_shared_owner_without_committing(monkeypatch, fail_at):
    graph, b, _ = setup_graph(monkeypatch)
    old = b.slot_to_expert
    b.topk_ids_cpu = torch.arange(144)
    transfer = Mock(side_effect=[None] * (fail_at - 1) + [RuntimeError("copy failed")])
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", transfer)
    monkeypatch.setattr(b.mapping, "update", Mock())
    with pytest.raises(RuntimeError, match="copy failed"):
        graph.update(b, 24)
    assert b.slot_to_expert == old
    b.mapping.update.assert_not_called()
    assert transfer.call_count == fail_at
    assert graph.manager.full_pool.owners == [None, graph.last]


def test_vmm_capture_and_dispatch_preserve_request_indices(monkeypatch):
    vmm, _, _ = setup_graph(monkeypatch)
    manager = vmm.manager
    manager.has_prefill = False
    descs = [
        BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=n * 6, num_reqs=n, uniform_token_count=6)
        for n in range(1, 6)
    ]
    graph = object.__new__(CudaGraphManager)
    graph._capture_descs = {CUDAGraphMode.FULL: descs}
    graph._candidates = {}
    graph._decode_descs = {(6, 0, 1): [descs[0], *descs]}
    graph._graphs_captured = True
    graph._lora_dispatch_map = {}
    manager.prepare_graph_capture(graph, lambda: False)

    assert graph._capture_descs[CUDAGraphMode.FULL] == descs[:4]
    assert not manager._supports_graph_descriptor(SimpleNamespace(uniform_token_count=1, num_tokens=12))
    for n in range(1, 5):
        assert graph.dispatch(n, n * 6, 6, 0) == descs[n - 1]
    assert graph.dispatch(5, 30, 6, 0).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_cached_local_copies_match_native_plan(expert_factory, manager_factory, native_runtime, monkeypatch, kind):
    layer, _ = expert_factory(kind, experts=71, slots=4)
    manager = manager_factory(layer)
    b = layer._expert_offload_binding
    weights = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    b.host_store.convert_to_native_layout(b.adapter, "cpu")
    plan = LocalExpertCopyPlan(b.host_store, b.resident)
    assert plan.matches(b.host_store, b.resident)
    assert not plan.matches(b.host_store, dict(b.resident))
    for ids in ((0, 1, 2, 3), (30, 31, 32, 33), (63, 64, 70, 0), (3, 5, 2, 6)):
        loads = tuple(zip(ids, range(4)))
        expected = TorchExpertTransfer._copy_parameters(b.host_store, b.resident, loads, None, ())
        assert plan.parameters(loads) == expected
    for bad in [((-1, 0),), ((71, 0),), ((0, -1),), ((0, 4),), ((1, 1), (3, 1))]:
        with pytest.raises(ValueError):
            plan.parameters(bad)
    monkeypatch.setattr(
        TorchExpertTransfer, "_copy_parameters", Mock(side_effect=AssertionError("resolved source twice"))
    )
    TorchExpertTransfer.copy_experts(b.adapter, b.host_store, b.resident, loads, "npu", copy_plan=plan)
    for name in b.resident:
        torch.testing.assert_close(b.resident[name].float(), weights[name][list(ids)].float())
    field = next(iter(b.host_store.prepared))
    b.host_store.prepared.pop(field)
    assert not plan.matches(b.host_store, b.resident)


def test_cached_local_copies_require_pinned_source(expert_factory, manager_factory, native_runtime, monkeypatch):
    layer, _ = expert_factory()
    manager_factory(layer)
    b = layer._expert_offload_binding
    b.host_store.convert_to_native_layout(b.adapter, "cpu")
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: False)
    with pytest.raises(ValueError, match="pinned"):
        LocalExpertCopyPlan(b.host_store, b.resident)


def test_full_buffer_keeps_last_layer_across_replays(monkeypatch):
    graph, b, stream = setup_graph(monkeypatch)
    graph.last = b
    b.topk_ids_cpu = torch.arange(36)
    b.observation_tokens_cpu[0] = 6
    pool = graph.manager.full_pool

    def load(binding, index, *, stream):
        pool.owners[index] = binding
        return 336

    pool._load = Mock(side_effect=load)
    graph.update(b, 6)
    graph.update(b, 6)
    pool._load.assert_called_once_with(b, 1, stream=stream)
    stream.synchronize.assert_called_once()
    assert b.lrc.observe.call_count == 2
    assert graph.stats[6]["steps"] == 2


@pytest.mark.parametrize(
    "reqs,rows,width,prefill", [(5, 30, 6, False), (2, 12, 6, True), (2, 11, 6, False), (4, 4, 1, False)]
)
def test_dispatch_rejects_mixed_or_unsupported_batches(monkeypatch, reqs, rows, width, prefill):
    graph, _, _ = setup_graph(monkeypatch)
    manager = graph.manager
    delegate = Mock()
    manager.has_prefill = prefill
    result = manager.dispatch_graph(delegate, reqs, rows, width, 0)
    assert result.cg_mode == CUDAGraphMode.NONE
    delegate.assert_not_called()
    manager.has_prefill = False
    assert manager.dispatch_graph(delegate, 4, 24, 6, 0) is delegate.return_value


def test_runner_requires_fixed_v41_verification_and_unrestricted_routing():
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v41_text"), dtype=torch.bfloat16, enforce_eager=False
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        scheduler_config=SimpleNamespace(async_scheduling=False),
    )
    options = SimpleNamespace(protected_positions=None, suffix_experts=None)
    spec = SimpleNamespace(method="dspark", num_speculative_tokens=5)
    runner = SimpleNamespace(
        speculative_config=spec, vllm_config=cfg, ascend_config=SimpleNamespace(expert_offload_config=options)
    )
    assert supports_vmm_runner(runner)
    for obj, field, invalid in (
        (spec, "num_speculative_tokens", 3),
        (spec, "method", "mtp"),
        (cfg.model_config, "dtype", torch.float16),
        (cfg.model_config, "enforce_eager", True),
        (cfg.scheduler_config, "async_scheduling", True),
        (cfg.model_config.hf_text_config, "model_type", "deepseek_v4"),
        (options, "protected_positions", 1),
        (options, "suffix_experts", 2),
        (cfg.compilation_config, "cudagraph_mode", CUDAGraphMode.NONE),
    ):
        value = getattr(obj, field)
        setattr(obj, field, invalid)
        assert not supports_vmm_runner(runner), field
        setattr(obj, field, value)


def test_layers_require_uniform_slots_and_vmm_apis(monkeypatch):
    import sys

    from vllm_ascend.distributed.expert_transfer import vmm_graph

    monkeypatch.setattr(vmm_graph, "_supports_lists", lambda b: b.supported)
    rt = Mock()
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=Mock()))
    layers = [
        SimpleNamespace(
            num_slots=48,
            num_experts=384,
            top_k=6,
            supported=True,
            host_store=SimpleNamespace(prepared={"weights": True}),
        )
        for _ in range(40)
    ]
    assert supports_vmm_layers(layers)
    assert not supports_vmm_layers(layers[:-1])
    layers[-1].num_slots = 52
    assert not supports_vmm_layers(layers)
    layers[-1].num_slots = 48
    layers[-1].supported = False
    assert not supports_vmm_layers(layers)
    layers[-1].supported = True
    rt.map_mem = None
    assert not supports_vmm_layers(layers)
