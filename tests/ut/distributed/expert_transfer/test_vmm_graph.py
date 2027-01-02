# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import LocalExpertCopyPlan, TorchExpertTransfer
from vllm_ascend.distributed.expert_transfer.vmm_graph import VMMWeights, supports_vmm_layers


def test_vmm_capture_and_dispatch_preserve_request_indices(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory(experts=16, slots=4, top_k=2)
    binding = layer._expert_offload_binding
    manager = manager_factory(layer)
    manager.vmm = Mock()
    manager.has_prefill = False
    descs = [
        BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=n * 4, num_reqs=n, uniform_token_count=4)
        for n in (1, 2, 4, 8)
    ]
    graph = object.__new__(CudaGraphManager)
    graph.device = binding.device
    graph._capture_descs = {CUDAGraphMode.FULL: descs}
    graph._candidates = {}
    padded = [descs[0], descs[0], descs[1]] + [descs[2]] * 2 + [descs[3]] * 4
    graph._decode_descs = {(4, 0, 1): padded}
    graph._graphs_captured = True
    graph._lora_dispatch_map = {}
    manager.prepare_graph_capture(graph, lambda: True)

    assert binding.topk_ids_cpu.numel() == binding.topk_weights_cpu.numel() == 8 * 4 * binding.top_k
    for n in range(1, 9):
        assert graph.dispatch(n, n * 4, 4, 0) == padded[n]
    for reqs, rows, width in [(9, 36, 4), (2, 7, 4), (4, 4, 1)]:
        assert graph.dispatch(reqs, rows, width, 0).cg_mode == CUDAGraphMode.NONE
    manager.has_prefill = True
    assert graph.dispatch(2, 8, 4, 0).cg_mode == CUDAGraphMode.NONE


def test_cached_local_copies_match_native_plan(expert_factory, manager_factory, native_runtime, monkeypatch):
    layer, _ = expert_factory(experts=71, slots=4)
    manager = manager_factory(layer)
    b = layer._expert_offload_binding
    weights = manager.full_pool.tensors
    b.host_store.convert_to_native_layout(b.adapter, "cpu")
    plan = LocalExpertCopyPlan(b.host_store, b.resident)
    uncached = TorchExpertTransfer._copy_parameters
    monkeypatch.setattr(
        TorchExpertTransfer, "_copy_parameters", Mock(side_effect=AssertionError("resolved source twice"))
    )
    # Cross 32-expert chunk boundaries and include the last, partial chunk.
    for ids in ((30, 31, 32, 33), (63, 64, 70, 0)):
        loads = tuple(zip(ids, range(4)))
        params = plan.parameters(loads)
        assert params == uncached(b.host_store, b.resident, loads, None, ())
        assert len(params) == (2 if ids[0] == 30 else 4) * len(weights)
        TorchExpertTransfer.copy_experts(b.adapter, b.host_store, b.resident, loads, "npu", copy_plan=plan)
        for name in b.resident:
            torch.testing.assert_close(b.resident[name].float(), weights[name][list(ids)].float())


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_layers_require_uniform_slots_and_vmm_apis(expert_factory, monkeypatch, kind):
    import sys

    layer, scheme = expert_factory(kind)
    binding = layer._expert_offload_binding
    binding.device = SimpleNamespace(type="npu")
    rt = Mock()
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=Mock()))
    assert supports_vmm_layers([binding] * 3)
    assert not supports_vmm_layers([binding, SimpleNamespace(num_slots=binding.num_slots + 1)])
    scheme.use_expert_weight_list = True
    assert not supports_vmm_layers([binding])
    scheme.use_expert_weight_list = False
    rt.map_mem = None
    assert not supports_vmm_layers([binding])


@pytest.fixture
def borrow_layers(expert_factory, manager_factory, native_runtime):
    layers = [expert_factory(experts=6, layer_name=str(i))[0] for i in range(3)]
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
    vmm.last = None
    view = {name: tensor.clone() for name, tensor in pool.buffers[0].items()}
    for name, tensor in view.items():
        target.resident[name] = tensor[: target.num_slots]
    vmm.views = {target: view}
    vmm.copy_plans = {target: LocalExpertCopyPlan(target.host_store, view)}
    manager.prepare_cache_observation(2, has_prefill=False)
    manager.graph_load_stream = Mock(npu_stream=123)
    target.topk_ids_cpu = torch.tensor([1, 2, 3, 4, 1, 2])  # Padding repeats the first row.
    target.topk_weights_cpu = torch.ones_like(target.topk_ids_cpu, dtype=torch.float32)
    target.observation_tokens_cpu.fill_(2)
    return manager, first, second, target, layers[2]


def test_replay_admits_hot_misses_and_reuses_resident_hits(borrow_layers):
    manager, _, second, target, _ = borrow_layers
    pool = manager.full_pool
    view = manager.vmm.views[target]
    # Expert 1 is resident. History favors 4 over the other misses, 2 and 3.
    target.lrc.observe(0, [[4, 1]])
    manager.vmm.update(target, 3)
    assert target.slot_to_expert == (4, 1)
    assert target.lrc.layer_step(0) == 3  # One prior step and two real rows.
    assert pool.owners == [None, second]
    ids = target.topk_ids_cpu
    mapped = target.mapping.remap(ids)
    for name, tensor in view.items():
        torch.testing.assert_close(tensor.float()[mapped], pool.buffers[1][name].float()[ids])

    ids[:4] = torch.tensor([1, 4, 4, 1])
    manager.vmm.update(target, 2)
    assert target.mapping.remap(ids[:4]).tolist() == [1, 0, 0, 1]
    manager.graph_load_stream.synchronize.assert_called_once()


def test_full_buffer_keeps_last_layer_across_replays(borrow_layers, monkeypatch):
    manager, _, _, target, _ = borrow_layers
    manager.vmm.last = target
    pool = manager.full_pool
    copy = Mock(wraps=TorchExpertTransfer.copy_experts)
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", copy)
    manager.vmm.update(target, 2)
    manager.vmm.update(target, 2)
    assert pool.owners[1] is target
    copy.assert_called_once()
    assert copy.call_args.args[2] is pool.buffers[1]
    assert target.lrc.layer_step(0) == 4


@pytest.mark.parametrize("guard", ["no_vmm", "unobserved", "padded"])
def test_ineligible_borrow_reloads_full_layer(borrow_layers, guard):
    manager, _, second, target, layer = borrow_layers
    if guard == "no_vmm":
        manager.vmm = None
    else:
        manager.prepare_cache_observation(int(guard == "padded"), has_prefill=False)
    ids = torch.tensor([[1, 2], [3, 4]])
    weights = torch.ones(2, 2)
    view, physical, actual, _ = target.prepare(layer, ids, weights)
    assert physical is ids and actual is weights
    assert target.slot_to_expert == (0, 1)
    assert manager.full_pool.owners == [target, second]
    assert view.w13_weight is manager.full_pool.buffers[0]["w13_weight"]
    assert manager.get_comm.call_args.args[-1] == target.num_experts
    assert target.lrc.layer_step(0) == manager.num_observed_tokens


@pytest.mark.parametrize("replay,fail_at", [(False, 1), (True, 1), (True, 2)])
def test_failed_borrow_does_not_publish_slots(borrow_layers, monkeypatch, replay, fail_at):
    manager, _, second, target, layer = borrow_layers
    before = target.mapping.host_map.clone()
    transfer = Mock(side_effect=[None] * (fail_at - 1) + [RuntimeError("copy failed")])
    monkeypatch.setattr(TorchExpertTransfer, "copy_experts", transfer)
    with pytest.raises(RuntimeError, match="copy failed"):
        if replay:
            manager.vmm.update(target, 2)
        else:
            target.prepare(layer, torch.tensor([[1, 2], [3, 4]]), torch.ones(2, 2))
    assert target.slot_to_expert == (0, 1)
    assert torch.equal(target.mapping.host_map, before)
    assert manager.full_pool.owners == [None, second]


def test_borrow_maps_full_view_and_invalidates_only_first_buffer(borrow_layers):
    manager, first, second, target, layer = borrow_layers
    pool = manager.full_pool
    reference = {name: tensor.clone() for name, tensor in pool.buffers[1].items()}
    weights = torch.ones(2, 2)
    # The first batch needs every nonresident expert, so H2D volume equals a full reload.
    for routes in ([[2, 3], [4, 5]], [[1, 3], [5, 3]]):
        ids = torch.tensor(routes)
        view, mapped, actual, _ = target.prepare(layer, ids, weights)
        assert actual is weights
        assert pool.owners == [None, second]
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
