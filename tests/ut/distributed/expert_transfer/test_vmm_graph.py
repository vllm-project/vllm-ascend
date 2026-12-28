# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.distributed.expert_transfer import vmm_graph
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager, LayerOffloadBinding
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertMapBuffer
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.vmm_graph import VMMWeights, supports_vmm_layers


@pytest.fixture
def vmm_layer(native_runtime):
    graph = object.__new__(VMMWeights)
    graph.manager = manager = ExpertOffloadManager()
    manager.vmm_candidate = True
    manager.vmm = graph
    graph.last = object()
    manager.graph_load_stream = stream = Mock()
    manager.full_pool.owners = [object(), graph.last]
    b = object.__new__(LayerOffloadBinding)
    b.num_slots = 48
    b.top_k = 6
    b.device = torch.device("cpu")
    b.slot_to_expert = tuple(range(24)) + tuple(range(200, 224))
    b.adapter = Mock()
    b.host_store = Mock()
    b.cache_stats_log_interval = 0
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


@pytest.mark.parametrize("rows,distinct", [(6, 32), (12, 48), (12, 49), (18, 108), (24, 128), (24, 129), (24, 144)])
def test_dynamic_routes_use_one_stable_view(vmm_layer, monkeypatch, rows, distinct):
    graph, b, stream = vmm_layer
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
        stream.synchronize.reset_mock()
        graph.update(b, rows)
        assert stream.synchronize.call_count == int(bool(writes))
        assert graph.views[b] is view
        assert b.mapping.device_map.data_ptr() == ptr
        assert sorted(writes) == sorted(needed - previous)
        assert list(b.slot_to_expert) == view[:48]
        mapped = b.mapping.remap(b.topk_ids_cpu).tolist()
        assert min(mapped) >= 0 and [view[i] for i in mapped] == b.topk_ids_cpu.tolist()
        assert graph.manager.full_pool.owners[1] is graph.last
        if n > 48:
            assert graph.manager.full_pool.owners[0] is None


def test_admit_hot_misses_then_observe_during_dma(vmm_layer, monkeypatch):
    graph, b, stream = vmm_layer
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
    events.clear()
    b.topk_ids_cpu = torch.tensor([48, 49, 0, 1, 2, 3] * 12)
    graph.update(b, 12)
    assert events == ["observe"]


@pytest.mark.parametrize("fail_at", [1, 2])
def test_failed_transfer_invalidates_shared_owner_without_committing(vmm_layer, monkeypatch, fail_at):
    graph, b, _ = vmm_layer
    old = b.slot_to_expert
    b.topk_ids_cpu = torch.arange(144)
    transfer = Mock(side_effect=[None] * (fail_at - 1) + [RuntimeError("copy failed")])
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", transfer)
    monkeypatch.setattr(b.mapping, "update", Mock())
    with pytest.raises(RuntimeError, match="copy failed"):
        graph.update(b, 24)
    assert b.slot_to_expert == old
    b.mapping.update.assert_not_called()
    assert graph.manager.full_pool.owners == [None, graph.last]


def test_vmm_capture_and_dispatch_preserve_request_indices():
    manager = ExpertOffloadManager()
    manager.vmm_candidate = True
    manager.vmm = Mock()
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
    for reqs, rows, width in [(5, 30, 6), (2, 11, 6), (4, 4, 1)]:
        assert graph.dispatch(reqs, rows, width, 0).cg_mode == CUDAGraphMode.NONE
    manager.has_prefill = True
    assert graph.dispatch(2, 12, 6, 0).cg_mode == CUDAGraphMode.NONE


def test_cached_local_copies_match_native_plan(expert_factory, manager_factory, native_runtime, monkeypatch):
    layer, _ = expert_factory(experts=71, slots=4)
    manager = manager_factory(layer)
    b = layer._expert_offload_binding
    weights = manager.full_pool.tensors
    b.host_store.convert_to_native_layout(b.adapter, "cpu")
    plan = LocalExpertCopyPlan(b.host_store, b.resident)
    assert not plan.matches(b.host_store, dict(b.resident))
    uncached = TorchExpertTransfer._copy_parameters
    monkeypatch.setattr(
        TorchExpertTransfer, "_copy_parameters", Mock(side_effect=AssertionError("resolved source twice"))
    )
    # Cross 32-expert chunk boundaries and include the last, partial chunk.
    for ids in ((30, 31, 32, 33), (63, 64, 70, 0)):
        loads = tuple(zip(ids, range(4)))
        assert plan.parameters(loads) == uncached(b.host_store, b.resident, loads, None, ())
        TorchExpertTransfer.copy_experts(b.adapter, b.host_store, b.resident, loads, "npu", copy_plan=plan)
        for name in b.resident:
            torch.testing.assert_close(b.resident[name].float(), weights[name][list(ids)].float())
    for bad in [((-1, 0),), ((71, 0),), ((0, -1),), ((0, 4),), ((1, 1), (3, 1))]:
        with pytest.raises(ValueError):
            plan.parameters(bad)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: False)
    with pytest.raises(ValueError, match="pinned"):
        LocalExpertCopyPlan(b.host_store, b.resident)


def test_full_buffer_keeps_last_layer_across_replays(vmm_layer):
    graph, b, stream = vmm_layer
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


def test_layers_require_uniform_slots_and_vmm_apis(monkeypatch):
    import sys

    monkeypatch.setattr(vmm_graph, "_supports_weights", lambda b: b.supported)
    rt = Mock()
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=Mock()))
    layer = SimpleNamespace(
        num_slots=48, num_experts=384, top_k=6, supported=True, host_store=SimpleNamespace(prepared={"w": True})
    )
    layers = [layer] * 40
    assert supports_vmm_layers(layers, graph=True)
    assert not supports_vmm_layers(layers[:-1], graph=True)
    assert not supports_vmm_layers([*layers[:-1], SimpleNamespace(num_slots=52, top_k=6)], graph=True)
    layer.num_slots = 128
    assert supports_vmm_layers([layer], graph=False)
    assert not supports_vmm_layers(layers, graph=True)
    layer.num_slots = 48
    rt.map_mem = None
    assert not supports_vmm_layers([layer], graph=False)
    assert not supports_vmm_layers(layers, graph=True)


@pytest.mark.parametrize(("kind", "slots", "activation"), [("mxfp8", 2, "silu"), ("mxfp4", 2, "situ")])
def test_unsupported_layers_cannot_borrow(expert_factory, kind, slots, activation):
    layer, _ = expert_factory(kind, experts=slots + 1, slots=slots)
    binding = layer._expert_offload_binding
    binding.adapter.activation = activation
    binding.device = SimpleNamespace(type="npu")
    binding.host_store.prepared = {"w": True}
    assert not vmm_graph._supports_weights(binding)


@pytest.fixture
def borrow_layers(expert_factory, manager_factory, native_runtime):
    layers = [expert_factory(experts=10, layer_name=str(i))[0] for i in range(3)]
    manager = manager_factory(*layers)
    pool = manager.full_pool
    first, second, target = pool.bindings
    for binding in pool.bindings:
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    for binding in (first, second):
        pool.load_layer(binding)
    # CPU tensors model the private prefix of the full VMM view.
    vmm = manager.vmm = object.__new__(VMMWeights)
    vmm.manager = manager
    vmm.copy_plans = {}
    view = {name: tensor.clone() for name, tensor in pool.buffers[0].items()}
    for name, tensor in view.items():
        target.resident[name] = tensor[: target.num_slots]
    vmm.views = {target: view}
    manager.prepare_cache_observation(2, has_prefill=False)
    return manager, first, second, target, layers[2]


@pytest.mark.parametrize("guard", ["no_vmm", "restricted", "unobserved", "padded"])
def test_ineligible_borrow_reloads_full_layer(borrow_layers, guard):
    manager, _, second, target, layer = borrow_layers
    if guard == "no_vmm":
        manager.vmm = None
    elif guard == "restricted":
        target._uses_dspark_expert_pool = True
    else:
        manager.prepare_cache_observation(int(guard == "padded"), has_prefill=False)
    ids = torch.tensor([[1, 2], [3, 4]])
    weights = torch.ones(2, 2)
    view, physical, actual, _ = target.prepare(layer, ids, weights, allow_borrow=True)
    assert physical is ids and actual is weights
    assert target.slot_to_expert == (0, 1)
    assert manager.full_pool.owners == [target, second]
    assert view.w13_weight is manager.full_pool.buffers[0]["w13_weight"]
    assert manager.get_comm.call_args.args[-1] == target.num_experts
    assert target.lrc.layer_step(0) == manager.num_observed_tokens


def test_failed_borrow_invalidates_only_scratch_and_propagates(borrow_layers, monkeypatch):
    manager, _, second, target, layer = borrow_layers
    pool = manager.full_pool

    def fail_copy(*args, **kwargs):
        assert pool.owners == [None, second]
        raise RuntimeError("copy failed")

    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", fail_copy)
    with pytest.raises(RuntimeError, match="copy failed"):
        target.prepare(layer, torch.tensor([[1, 2], [3, 4]]), torch.ones(2, 2), allow_borrow=True)
    assert target.slot_to_expert == (0, 1)
    assert pool.owners == [None, second]


def test_borrow_maps_full_view_and_invalidates_only_first_buffer(borrow_layers):
    manager, first, second, target, layer = borrow_layers
    pool = manager.full_pool
    reference = {name: tensor.clone() for name, tensor in pool.buffers[1].items()}
    weights = torch.ones(2, 2)
    for routes in ([[1, 2], [3, 4]], [[1, 3], [5, 3]]):
        ids = torch.tensor(routes)
        view, mapped, actual, _ = target.prepare(layer, ids, weights, allow_borrow=True)
        assert actual is weights
        assert pool.owners == [None, second]
        assert not target.adapter.quant_scheme.use_expert_weight_list
        assert view.w13_weight.data_ptr() == target.resident["w13_weight"].data_ptr()
        for name, tensor in reference.items():
            torch.testing.assert_close(getattr(view, name).float()[mapped], tensor.float()[ids])
        assert manager.get_comm.call_args.args[-1] == target.num_experts
        assert target.mapping.host_map[list(target.slot_to_expert)].tolist() == [0, 1]
        assert (target.mapping.host_map >= 0).sum() == ids.unique().numel()
    assert target.lrc.layer_step(0) == 4
    assert pool.load_layer(second)[1] == 0
    manager.has_prefill = True
    assert pool.load_layer(first)[1] == first.num_experts - first.num_slots
