# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm.lora.request import LoRARequest, _TensorLoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager, WorkerLoRAManager

from vllm_ascend.lora import moe_dp
from vllm_ascend.lora.moe_dp import MoELoRACoordinator, lora_ids_to_slots, lora_slots_to_ids


class ExpertAdapterManager:
    """CPU expert shards with independent slot histories on the two workers."""

    def __init__(self, rank):
        self.rank = rank
        self.device = torch.device("cpu")
        self._adapter_manager = SimpleNamespace(lora_slots=2, lora_index_to_id=[11 if rank == 0 else 22, None])
        self.loaded = {11 if rank == 0 else 22}
        self.activations = 0
        self.fail_adapter = None

    def set_active_adapters(self, requests, mapping):
        assert mapping is None
        ids = sorted(request.lora_int_id for request in requests)
        for adapter_id in ids:
            if adapter_id == self.fail_adapter:
                raise FileNotFoundError(f"adapter {adapter_id} on rank {self.rank}")
            slots = self._adapter_manager.lora_index_to_id
            if adapter_id in slots:
                continue
            free = next((i for i, old_id in enumerate(slots) if old_id is None or old_id not in ids), None)
            assert free is not None
            slots[free] = adapter_id
            self.loaded.add(adapter_id)
            self.activations += 1

    def expert_delta(self, slots, inputs):
        # Different expert shards and adapters produce distinguishable deltas.
        # The expected values below are calculated from global adapter IDs.
        resident = self._adapter_manager.lora_index_to_id
        factors = torch.tensor([(adapter_id or 0) * (self.rank + 1) for adapter_id in resident], dtype=inputs.dtype)
        return torch.where(slots >= 0, inputs * factors[slots.clamp(min=0)], 0)


def test_slot_translation_preserves_padding_and_worker_local_layout():
    sender_slots = torch.tensor([11, 22, -1])
    receiver_slots = torch.tensor([22, -1, 11])
    adapter_ids = lora_slots_to_ids(torch.tensor([0, -1, 1, 0]), sender_slots)
    torch.testing.assert_close(adapter_ids, torch.tensor([11, -1, 22, 11]))
    torch.testing.assert_close(lora_ids_to_slots(adapter_ids, receiver_slots), torch.tensor([2, -1, 0, 2]))
    # A zero global ID always means base, even if the slot table contains zero.
    assert lora_ids_to_slots(torch.tensor([0, 11]), torch.tensor([11, 0])).tolist() == [-1, 0]
    assert lora_ids_to_slots(torch.empty(0, dtype=torch.long), receiver_slots).numel() == 0


def test_single_dp_uses_existing_slot_indices():
    indices = torch.tensor([1, -1, 0])
    assert lora_slots_to_ids(indices, None) is indices
    assert lora_ids_to_slots(indices, None) is indices


@pytest.mark.parametrize(("dp_size", "has_context"), [(1, True), (2, False)])
def test_coordinator_is_disabled_without_cross_dp_expert_lora(dp_size, has_context):
    model = torch.nn.Linear(2, 2)
    if has_context:
        model._ascend_moe_lora_context = SimpleNamespace(punica_wrapper=Mock())
    with patch.object(moe_dp, "get_ep_group") as get_group:
        assert MoELoRACoordinator.from_model(model, ExpertAdapterManager(0), dp_size=dp_size) is None
    get_group.assert_not_called()


def test_cross_dp_rejects_manager_that_unloads_adapters_on_empty_requests():
    model = torch.nn.Linear(2, 2)
    wrapper = Mock(spec=[])
    model._ascend_moe_lora_context = SimpleNamespace(punica_wrapper=wrapper)
    manager = object.__new__(WorkerLoRAManager)
    manager.device = torch.device("cpu")
    manager._adapter_manager = SimpleNamespace(lora_slots=2)
    with (
        patch.object(moe_dp, "get_ep_group") as get_group,
        pytest.raises(TypeError, match="LRUCacheWorkerLoRAManager"),
    ):
        MoELoRACoordinator.from_model(model, manager, dp_size=2)
    get_group.assert_not_called()
    assert not hasattr(wrapper, "moe_lora_slot_ids")


def test_coordinator_binds_existing_contexts_without_wrapper_type_dependency():
    wrapper = Mock()
    other_wrapper = Mock()
    model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in range(3)))
    for layer, punica in zip(model, [wrapper, wrapper, other_wrapper]):
        layer._ascend_moe_lora_context = SimpleNamespace(punica_wrapper=punica)
    manager = object.__new__(LRUCacheWorkerLoRAManager)
    manager.device = torch.device("cpu")
    manager._adapter_manager = SimpleNamespace(lora_slots=2)
    with patch.object(moe_dp, "get_ep_group", return_value=SimpleNamespace(cpu_group="cpu")):
        coordinator = MoELoRACoordinator.from_model(model, manager, dp_size=2)
    assert coordinator is not None
    assert coordinator.worker_manager is manager
    assert coordinator.cpu_group == "cpu"
    assert wrapper.moe_lora_slot_ids is coordinator.slot_ids
    assert other_wrapper.moe_lora_slot_ids is coordinator.slot_ids


@pytest.mark.parametrize("reload_first", [False, True])
def test_local_reload_survives_request_deduplication(reload_first):
    coordinator = MoELoRACoordinator(ExpertAdapterManager(0), [], None)
    requests = [
        LoRARequest("A", 11, "/a", load_inplace=reload_first),
        LoRARequest("A", 11, "/a", load_inplace=not reload_first),
    ]
    with patch.object(coordinator, "_gather", side_effect=lambda value: [value]):
        merged = coordinator._required_adapters(requests)
    assert merged[11].load_inplace
    assert [r.load_inplace for r in requests] == [reload_first, not reload_first]


@pytest.mark.parametrize("name, path, is_3d", [("B", "/a", False), ("A", "/other", False), ("A", "/a", True)])
def test_same_id_requires_matching_adapter_identity(name, path, is_3d):
    coordinator = MoELoRACoordinator(ExpertAdapterManager(0), [], None)
    requests = [LoRARequest("A", 11, "/a"), LoRARequest(name, 11, path, is_3d_lora_weight=is_3d)]
    with (
        patch.object(coordinator, "_gather", side_effect=lambda value: [value]),
        pytest.raises(ValueError, match="Conflicting LoRA requests"),
    ):
        coordinator.synchronize(requests)


def test_slot_refresh_copies_only_changed_layouts_and_retries_failed_copies():
    manager = ExpertAdapterManager(0)
    coordinator = MoELoRACoordinator(manager, [], None)
    slots = manager._adapter_manager.lora_index_to_id
    buffer = coordinator.slot_ids
    with patch.object(buffer, "copy_", wraps=buffer.copy_) as copy:
        coordinator._refresh_slot_ids()
        coordinator._refresh_slot_ids()
        assert copy.call_count == 1
        assert buffer.tolist() == [11, -1]
        slots[:] = [None, 22]
        copy.side_effect = RuntimeError("copy failed")
        with pytest.raises(RuntimeError, match="copy failed"):
            coordinator._refresh_slot_ids()
        copy.side_effect = None
        coordinator._refresh_slot_ids()
        assert copy.call_count == 3
        assert buffer.tolist() == [-1, 22]
        assert coordinator.slot_ids is buffer


def _check_base_only_step(rank, coordinator, manager):
    slots = manager._adapter_manager.lora_index_to_id
    with (
        patch.object(coordinator, "_gather", wraps=coordinator._gather) as gather,
        patch.object(manager, "set_active_adapters", wraps=manager.set_active_adapters) as activate,
    ):
        # A length-one table would otherwise broadcast into both device slots.
        if rank == 0:
            slots.pop()
        with pytest.raises(RuntimeError, match="slot table length"):
            coordinator.synchronize([])
        assert gather.call_count == 1
        if rank == 0:
            slots.append(None)
        slots[:] = [None, None]
        gather.reset_mock()
        coordinator.synchronize([])
        assert coordinator.slot_ids.tolist() == [-1, -1]
        assert gather.call_count == 1
        activate.assert_not_called()
        with (
            pytest.raises(ValueError, match="synchronized MoE adapters"),
            coordinator.requests_for_local_mapping({LoRARequest("A", 11, "/a")}),
        ):
            pytest.fail("An empty union must still guard local mappings")
        coordinator.finish_step()


def _check_request_metadata(rank, coordinator, manager):
    tensor_request = _TensorLoRARequest("A", 11, "/a", _lora_tensors={"weight": torch.ones(2)}, _peft_config={"r": 1})
    # One rank rejects a worker-local request while its peer has no requests.
    # Neither rank may enter activation or send any tensor in the collective.
    with (
        patch.object(coordinator, "_gather", wraps=coordinator._gather) as gather,
        patch.object(manager, "set_active_adapters", wraps=manager.set_active_adapters) as activate,
    ):
        with pytest.raises(NotImplementedError, match="_TensorLoRARequest"):
            coordinator.synchronize([tensor_request] if rank == 0 else [])
        gather.assert_called_once_with((None if rank == 0 else {}, None))
        activate.assert_not_called()

        # Same checkpoint, different serving metadata and reload policy. Both
        # owners must reload exactly once, then accept the original local mapping.
        request = LoRARequest("A", 11, "/a", base_model_name="model" if rank else None, load_inplace=bool(rank))
        coordinator.synchronize([request])
        activate.assert_called_once()
        (merged,) = activate.call_args.args[0]
        assert merged.load_inplace
        assert request.load_inplace == bool(rank)
        with coordinator.requests_for_local_mapping({request}) as pending:
            assert not pending
        with (
            pytest.raises(NotImplementedError, match="_TensorLoRARequest"),
            coordinator.requests_for_local_mapping({tensor_request}),
        ):
            pytest.fail("Tensor request bypassed the local guard")
        coordinator.finish_step()


def _dp_worker(rank, init_method):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=30))
    try:
        manager = ExpertAdapterManager(rank)
        wrapper = SimpleNamespace()
        coordinator = MoELoRACoordinator(manager, [wrapper], dist.group.WORLD)
        slot_buffer = wrapper.moe_lora_slot_ids.data_ptr()
        requests = [LoRARequest("A", 11, "/a"), LoRARequest("B", 22, "/b")]

        # Both ranks started with slot 0 occupied by different adapters. Each
        # receiver must load the remote adapter's expert shard before routing.
        coordinator.synchronize({requests[rank]})
        assert set(manager._adapter_manager.lora_index_to_id) == {11, 22}
        local_slots = torch.tensor([0, -1], dtype=torch.long)
        wire_ids = lora_slots_to_ids(local_slots, coordinator.slot_ids)
        gathered = [torch.empty_like(wire_ids) for _ in range(2)]
        dist.all_gather(gathered, wire_ids)
        global_ids = torch.cat(gathered)
        torch.testing.assert_close(global_ids, torch.tensor([11, -1, 22, -1]))
        recovered = lora_ids_to_slots(global_ids, coordinator.slot_ids)
        inputs = torch.arange(1, 5, dtype=torch.float32)
        reference = torch.tensor([11.0, 0.0, 66.0, 0.0]) * (rank + 1)
        torch.testing.assert_close(manager.expert_delta(recovered, inputs), reference)

        # Exercise the wire metadata with a real CPU AlltoAll as well.
        received_ids = torch.empty_like(wire_ids)
        dist.all_to_all_single(received_ids, wire_ids)
        received_slots = lora_ids_to_slots(received_ids, coordinator.slot_ids)
        expected = torch.tensor([11.0, 22.0]) * (rank + 1) if rank == 0 else torch.zeros(2)
        torch.testing.assert_close(manager.expert_delta(received_slots, torch.ones(2)), expected)

        # An idle DP rank still participates and loads the peer's adapter.
        # A third adapter reuses a cache slot; graph-captured pointers stay valid.
        coordinator.finish_step()
        coordinator.synchronize(set() if rank == 0 else {LoRARequest("C", 33, "/c")})
        assert 33 in manager._adapter_manager.lora_index_to_id
        assert wrapper.moe_lora_slot_ids.data_ptr() == slot_buffer
        recovered = lora_ids_to_slots(torch.tensor([33, -1]), coordinator.slot_ids)
        torch.testing.assert_close(
            manager.expert_delta(recovered, torch.ones(2)), torch.tensor([33.0, 0.0]) * (rank + 1)
        )

        _check_base_only_step(rank, coordinator, manager)
        _check_request_metadata(rank, coordinator, manager)

        # The union capacity, rather than only the local request count, matters.
        coordinator.finish_step()
        with pytest.raises(ValueError, match="--max-loras"):
            coordinator.synchronize(set(requests) if rank == 0 else {LoRARequest("C", 33, "/c")})
        with coordinator.requests_for_local_mapping(set(requests)) as pending:
            assert pending == set(requests)

        with pytest.raises(ValueError, match="Conflicting LoRA requests"):
            coordinator.synchronize({LoRARequest("A", 11, "/a" if rank == 0 else "/different")})

        # Only one worker fails to load. Both must report it before entering
        # model collectives; the successful peer must not hang in an AlltoAll.
        if rank == 1:
            manager.fail_adapter = 44
        with pytest.raises(RuntimeError, match="activation failed.*FileNotFoundError"):
            coordinator.synchronize({LoRARequest("D", 44, "/missing")} if rank == 0 else set())
        with coordinator.requests_for_local_mapping(set(requests)) as pending:
            assert pending == set(requests)
        # A failed step must not suppress activation or poison the next union.
        manager.fail_adapter = None
        coordinator.synchronize({LoRARequest("D", 44, "/valid")} if rank == 1 else set())
        assert 44 in manager._adapter_manager.lora_index_to_id
        coordinator.finish_step()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_cross_dp_residency_routing_and_collective_errors(tmp_path):
    mp.spawn(_dp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
