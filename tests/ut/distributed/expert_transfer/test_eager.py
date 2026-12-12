# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import (
    ACL_MEMCPY_DEVICE_TO_DEVICE,
    ACL_MEMCPY_HOST_TO_DEVICE,
)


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


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_lrc_keeps_hits_and_retains_hot_expert(expert_factory, manager_factory, kind):
    layer, _ = expert_factory(kind, slots=3, cache_stats_log_interval=1)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    load = Mock(wraps=binding.load_resident)
    binding.load_resident = load
    reference = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    loads = 0
    for expert in (0, 0, 0, 3, 0):
        manager.prepare_cache_observation(1, has_prefill=False)
        ids, weights = torch.tensor([[expert, expert]]), torch.tensor([[0.6, 0.4]])
        view, physical, _, _ = binding.prepare(layer, ids, weights)
        loads += len(load.call_args.args[1])
        for name in binding.adapter.output_names:
            torch.testing.assert_close(getattr(view, name)[physical.long()], reference[name][ids])
    assert loads == 1
    assert binding.lrc.layer_step(0) == 5
    assert binding.cache_hits == 4 and binding.cache_misses == 1
    assert binding.cache_loads == 1


def test_lrc_without_router_term_never_reads_router_weights(expert_factory, manager_factory):
    layer, _ = expert_factory(cache_router_weight=0.0)
    manager = manager_factory(layer)
    manager.prepare_cache_observation(1, has_prefill=False)

    class DeviceWeights:
        def detach(self):
            pytest.fail("zero router weight must not introduce score D2H")

    layer._expert_offload_binding.prepare(layer, torch.tensor([[4, 5]]), DeviceWeights())


def test_lrc_full_pool_observes_decode_only_and_preserves_residency(expert_factory, manager_factory):
    layer, _ = expert_factory(cache_stats_log_interval=1)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    before = binding.slot_to_expert
    ids, weights = torch.tensor([[0, 1], [2, 3]]), torch.full((2, 2), 0.5)
    manager.prepare_cache_observation(2, has_prefill=False)
    view, physical, _, _ = binding.prepare(layer, ids, weights)
    assert view.w13_weight is manager.full_pool.tensors["w13_weight"]
    assert physical is ids and binding.slot_to_expert == before
    assert binding.lrc.layer_step(0) == 2
    assert binding.cache_fallbacks == 1
    assert binding.cache_hits == binding.cache_misses == 0
    assert binding.cache_loads == binding.num_experts - binding.num_slots
    manager.prepare_cache_observation(0, has_prefill=True)
    binding.prepare(layer, ids, weights)
    assert binding.lrc.layer_step(0) == 2
    # A profile/dummy decode-shaped call also leaves history alone.
    manager.prepare_cache_observation(0, has_prefill=False)
    binding.prepare(layer, torch.tensor([[4, 5]]), weights[:1])
    assert binding.lrc.layer_step(0) == 2


def test_suppressed_decode_skips_lrc_history_and_cache_stats(expert_factory, manager_factory):
    layer, _ = expert_factory(cache_stats_log_interval=1)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    ids, weights = torch.tensor([[4, 5]]), torch.full((1, 2), 0.5)

    with manager.suppress_cache_observation():
        manager.prepare_cache_observation(1, has_prefill=False)
        binding.prepare(layer, ids, weights)
    assert binding.lrc.layer_step(0) == 0
    assert binding.cache_calls == 0

    manager.prepare_cache_observation(1, has_prefill=False)
    binding.prepare(layer, ids, weights)
    assert binding.lrc.layer_step(0) == 1
    assert binding.cache_calls == 1


@pytest.mark.parametrize("kind", ["mxfp4", "mxfp8"])
def test_full_pool_fallback_counts_host_loads_on_rebuild_and_reuse(
    expert_factory, manager_factory, native_runtime, kind
):
    layer, _ = expert_factory(kind, experts=6, slots=2, cache_stats_log_interval=1)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    bytes_per_expert = sum(t.expert_bytes for t in binding.host_store.prepared.values())
    assert bytes_per_expert > 0
    residents = binding.slot_to_expert
    ids, weights = torch.tensor([[0, 1], [2, 3]]), torch.full((2, 2), 0.5)

    for calls, host_loads, device_loads in ((1, 4, 2), (2, 0, 0)):
        native_runtime.calls.clear()
        manager.prepare_cache_observation(2, has_prefill=False)
        view, physical, _, _ = binding.prepare(layer, ids, weights)
        copies = [call for call in native_runtime.calls if isinstance(call, tuple)]
        assert sum(size for direction, size in copies if direction == ACL_MEMCPY_HOST_TO_DEVICE) == (
            host_loads * bytes_per_expert
        )
        assert sum(size for direction, size in copies if direction == ACL_MEMCPY_DEVICE_TO_DEVICE) == (
            device_loads * bytes_per_expert
        )
        assert view.w13_weight is manager.full_pool.tensors["w13_weight"]
        assert physical is ids and binding.slot_to_expert == residents
        assert binding.cache_calls == binding.cache_fallbacks == calls
        assert binding.cache_hits == binding.cache_misses == 0
        assert binding.cache_loads == 4
        assert binding.cache_h2d_bytes == 4 * bytes_per_expert


def test_lrc_no_router_term_needs_no_score_transfer(expert_factory, manager_factory):
    layer, _ = expert_factory(cache_router_weight=0.0)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    manager.prepare_cache_observation(1, has_prefill=False)
    binding.prepare(layer, torch.tensor([[4, 5]]))
    assert binding.lrc.layer_step(0) == 1
    assert binding.topk_weights_cpu is None


def test_lrc_requires_weights_and_planning_does_not_observe(expert_factory, manager_factory):
    layer, _ = expert_factory()
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    manager.prepare_cache_observation(1, has_prefill=False)
    for _ in range(2):
        binding.plan_expert_loads({4, 5})
    assert binding.lrc.layer_step(0) == 0
    with pytest.raises(ValueError, match="requires topk_weights"):
        binding.prepare(layer, torch.tensor([[4, 5]]))
    assert binding.lrc.layer_step(0) == 0
    with pytest.raises(ValueError, match="capacity"):
        binding.plan_expert_loads({0, 1, 2})


def test_layer_histories_are_independent(expert_factory, manager_factory):
    first, _ = expert_factory()
    second, _ = expert_factory(layer_name="model.layers.1.mlp.experts")
    manager = manager_factory(first, second)
    manager.prepare_cache_observation(1, has_prefill=False)
    first._expert_offload_binding.prepare(first, torch.tensor([[0, 0]]), torch.tensor([[0.6, 0.4]]))
    left, right = first._expert_offload_binding.lrc, second._expert_offload_binding.lrc
    assert left is not right and left.layer_step(0) == 1 and right.layer_step(0) == 0
