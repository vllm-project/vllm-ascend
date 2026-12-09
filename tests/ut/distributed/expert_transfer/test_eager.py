# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_config import CpuMoeConfig, ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager, LayerOffloadBinding


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_expert_binding_requires_bf16(expert_factory, dtype):
    layer, scheme = expert_factory()
    layer.activation = MoEActivation.SILU
    layer.moe_config.swiglu_limit = 10.0
    layer.moe_config.in_dtype = dtype
    layer.apply_router_weight_on_input = False
    config = ExpertOffloadConfig(enabled=True, num_device_experts=2, cpu_moe=CpuMoeConfig(enabled=True))
    if dtype == torch.float16:
        with pytest.raises(ValueError, match="CPU MoE requires BF16 activations"):
            LayerOffloadBinding(layer, scheme, config)
    else:
        assert LayerOffloadBinding(layer, scheme, config).cpu_config.enabled


def test_cpu_comm_setup_failure_can_retry_before_submission(expert_factory, manager_factory, monkeypatch):
    layer, _ = expert_factory()
    manager = manager_factory(layer)
    manager.has_prefill = False
    binding = layer._expert_offload_binding
    binding.cpu_execution = Mock()
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    ids = torch.tensor([[0, 1]])
    weights = torch.tensor([[0.25, 0.75]])
    x = torch.ones((1, 64), dtype=torch.bfloat16)
    comm, task = object(), object()
    manager.get_comm.side_effect = [RuntimeError("comm setup failed"), comm]
    binding.cpu_execution.prepare.return_value = ids, weights, task
    with pytest.raises(RuntimeError, match="comm setup failed"):
        binding.prepare_cpu(layer, x, ids, weights)
    binding.cpu_execution.prepare.assert_not_called()
    _, slots, scores, actual_comm, actual_task = binding.prepare_cpu(layer, x, ids, weights)
    binding.cpu_execution.prepare.assert_called_once_with(x, ids, weights)
    assert slots is ids and scores is weights and actual_comm is comm and actual_task is task


def test_enabled_offload_rejects_models_without_bound_layers(monkeypatch):
    manager = ExpertOffloadManager()
    allocate = Mock()
    monkeypatch.setattr(manager.full_pool, "allocate", allocate)

    with pytest.raises(ValueError, match="expert offload is enabled.*no layers.*offload bindings"):
        manager.initialize(torch.nn.Linear(2, 2))

    allocate.assert_not_called()
    assert manager.bindings == {}


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_loading_decode_prefill_and_capacity_fallback(expert_factory, manager_factory, kind):
    layer, scheme = expert_factory(kind)
    binding = layer._expert_offload_binding
    reference = torch.nn.Module()
    reference.activation = layer.activation
    for name in binding.adapter.tensor_names:
        reference.register_parameter(
            name, torch.nn.Parameter(getattr(layer, name).detach().clone(), requires_grad=False)
        )
    scheme.process_weights_after_loading(reference)
    checkpoint = layer.w13_weight.detach()
    manager = manager_factory(layer)
    checkpoint.zero_()
    assert binding.host_store.tensors["w13_weight"].float().sum() > 0
    addresses = {name: value.data_ptr() for name, value in binding.resident.items()}
    map_addresses = (binding.mapping.host_map.data_ptr(), binding.mapping.device_map.data_ptr())
    for prefill, logical in (
        (False, [[4, 5]]),
        (False, [[1, 4]]),
        (True, [[0, 5]]),
        (False, [[0, 1], [2, 3]]),
        (False, [[2, 2]]),
    ):
        manager.has_prefill = prefill
        ids = torch.tensor(logical, dtype=torch.int32)
        before = binding.slot_to_expert
        weights = torch.ones_like(ids, dtype=torch.float32)
        view, physical, actual_weights, _ = binding.prepare(layer, ids, weights)
        assert actual_weights is weights
        full_pool = prefill or ids.unique().numel() > binding.num_slots
        assert manager.get_comm.call_args.args[-1] == (binding.num_experts if full_pool else binding.num_slots)
        if full_pool:
            assert torch.equal(physical, ids)
            assert binding.slot_to_expert == before
        for name in binding.adapter.output_names:
            torch.testing.assert_close(
                getattr(view, name)[physical.long()].float(), getattr(reference, name)[ids.long()].float()
            )
    assert addresses == {name: value.data_ptr() for name, value in binding.resident.items()}
    assert map_addresses == (binding.mapping.host_map.data_ptr(), binding.mapping.device_map.data_ptr())


def test_full_pool_is_shared_between_layers(expert_factory, manager_factory):
    first, _ = expert_factory()
    second, _ = expert_factory(layer_name="model.layers.1.mlp.experts")
    for parameter in second.parameters():
        parameter.data.add_(3)
    manager = manager_factory(first, second)
    addresses = {name: value.data_ptr() for name, value in manager.full_pool.tensors.items()}
    for layer in (first, second, first):
        binding = layer._expert_offload_binding
        view, physical, _, _ = binding.prepare(layer, torch.tensor([[1, 4]]), torch.ones((1, 2)))
        expected = binding.adapter.load_experts(binding.host_store, (1, 4), "cpu")
        for name in binding.adapter.output_names:
            torch.testing.assert_close(getattr(view, name)[physical.long()].reshape_as(expected[name]), expected[name])
        assert addresses == {name: value.data_ptr() for name, value in manager.full_pool.tensors.items()}


@pytest.mark.parametrize("experts", [6, 7])
def test_full_pool_rejects_incompatible_layers(expert_factory, monkeypatch, experts):
    first, _ = expert_factory()
    second, _ = expert_factory(experts=experts, layer_name="model.layers.1.mlp.experts")
    bindings = [layer._expert_offload_binding for layer in (first, second)]
    for layer, binding in zip((first, second), bindings):
        binding.initialize_storage(layer)
    if experts == 6:
        bindings[1].resident["w13_weight"] = bindings[1].resident["w13_weight"][..., :-1]
    allocation = Mock(return_value={})
    monkeypatch.setattr(bindings[0].adapter, "allocate_weights", allocation)
    manager = ExpertOffloadManager()
    with pytest.raises(ValueError, match="identical expert layouts.*model.layers.1"):
        manager.initialize(torch.nn.ModuleList((first, second)))
    assert manager.full_pool.tensors == {}
    allocation.assert_not_called()


def test_prefill_does_not_read_routes_on_cpu(expert_factory, manager_factory):
    layer, _ = expert_factory()
    manager = manager_factory(layer)

    class DeviceRoutes:
        def detach(self):
            pytest.fail("prefill must not copy routes to the CPU")

    routes = DeviceRoutes()
    weights = torch.ones((1, 2))
    view, physical, actual_weights, _ = layer._expert_offload_binding.prepare(layer, routes, weights)
    assert physical is routes
    assert actual_weights is weights
    assert view.w13_weight is manager.full_pool.tensors["w13_weight"]
