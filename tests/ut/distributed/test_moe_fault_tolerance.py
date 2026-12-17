# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator, _NpuAll2AllManager
from vllm_ascend.ops.fused_moe import moe_comm_method
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    scale_from_float_to_int64,
)
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.sentinel import npu_worker_sentinel as sentinel_module
from vllm_ascend.worker.sentinel.eplb_redistribute import _reload_local_expert_slots
from vllm_ascend.worker.sentinel.npu_worker_sentinel import WorkerSentinel


class FakeSymmBuffer:
    def __init__(self):
        self.ep_world_size = 4
        self.mask_buffer: torch.Tensor
        self.ccl = torch.ones(32, dtype=torch.uint8)

    def clean_mask_buffer(self):
        if not hasattr(self, "mask_buffer"):
            self.mask_buffer = torch.zeros(self.ep_world_size, dtype=torch.int32)
        else:
            self.mask_buffer.zero_()

    def update_mask_buffer(self, rank, masked):
        self.mask_buffer[rank] = int(masked)

    def get_local_buffer_tensor(self, dtype):
        assert dtype == torch.uint8
        return self.ccl


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Core retires device groups on main only")
@pytest.mark.parametrize("group, mega_moe", [("dp", False), ("ep", False), ("ep", True), ("eplb", False)])
def test_scale_down_retires_collectives_but_preserves_ep_mask(group, mega_moe):
    communicator = object.__new__(NPUCommunicator)
    communicator.unique_name = f"{group}:0"
    communicator.is_ep_communicator = group == "ep"
    manager = _NpuAll2AllManager(4, torch.device("cpu"))
    communicator.all2all_manager = manager
    assert not manager.support_fault_tolerance
    if mega_moe:
        buffer = FakeSymmBuffer()
        manager.bind_mega_moe_buffer(buffer)
    if group == "ep":
        manager.set_num_local_physical_experts(2)
        manager.update_mask(3)
        elastic_info = manager.get_elastic_info()

    retired = communicator.retire_device_collectives()
    assert communicator.all2all_manager is None
    assert retired.retire_device_collectives() is retired
    if group == "ep":
        assert retired.all2all_manager is manager
        assert manager.query_active_mask().tolist() == [0, 0, 0, 1]
        if mega_moe:
            manager.update_mask(2)
            assert buffer.mask_buffer.tolist() == [0, 0, 1, 1]
        else:
            assert manager.get_elastic_info() is elastic_info
    else:
        assert retired.all2all_manager is None
    retired.destroy()
    assert retired.all2all_manager is None
    assert not manager.has_mega_moe_buffer


def test_mega_moe_warmup_binds_mask_before_first_operator_call():
    manager = _NpuAll2AllManager(4, torch.device("cpu"))
    comm = object.__new__(moe_comm_method.FusedMC2CommImpl)
    comm.token_dispatcher = SimpleNamespace(fault_tolerance_enabled=True)
    comm.mega_moe_buffer_params = Mock(return_value={"num_experts": 8, "num_max_tokens_per_rank": 4, "num_topk": 2})
    buffer = FakeSymmBuffer()
    comm.get_symm_buffer_for_mega_moe = Mock(return_value=buffer)
    group = SimpleNamespace(ranks=list(range(4)), device_group=object())
    with (
        patch.object(moe_comm_method, "is_950", return_value=False),
        patch.object(moe_comm_method, "get_mc2_group", return_value=group),
        patch.object(moe_comm_method, "get_ep_group", return_value=group),
        patch.object(moe_comm_method, "get_ep_all2all_manager", return_value=manager),
    ):
        assert comm._init_mega_moe_symm_buffer(is_decode_only_node=False) is buffer

    assert manager.has_mega_moe_buffer
    assert buffer.mask_buffer.tolist() == [0, 0, 0, 0]
    comm.get_symm_buffer_for_mega_moe.assert_called_once_with(group.device_group, 8, 4, 2)


def test_mega_moe_cleanup_and_mask_replay_preserve_captured_storage():
    manager = _NpuAll2AllManager(4, torch.device("cpu"))
    first_buffer = FakeSymmBuffer()
    manager.bind_mega_moe_buffer(first_buffer)
    manager.update_mask(1)
    second_buffer = FakeSymmBuffer()
    manager.bind_mega_moe_buffer(second_buffer)
    buffers = first_buffer, second_buffer
    addresses = [buffer.mask_buffer.data_ptr() for buffer in buffers]
    for buffer in buffers:
        assert buffer.mask_buffer.tolist() == [0, 1, 0, 0]

    manager.clean_buffers()
    assert not manager.query_active_mask().any()
    for buffer in buffers:
        assert not buffer.ccl.any()
        assert not buffer.mask_buffer.any()

    manager.update_mask(1)
    manager.update_mask(3)
    manager.update_mask(1, False)
    assert manager.query_active_mask().tolist() == [0, 0, 0, 1]
    for buffer, address in zip(buffers, addresses):
        assert buffer.mask_buffer.tolist() == [0, 0, 0, 1]
        assert buffer.mask_buffer.data_ptr() == address
    assert not manager.get_elastic_info().any()


def test_mc2_elastic_info_stays_dense_and_keeps_its_address():
    manager = _NpuAll2AllManager(4, torch.device("cpu"))
    info = manager.get_elastic_info()
    address = info.data_ptr()
    manager.set_num_local_physical_experts(8)
    manager.update_mask(1)
    manager.clean_buffers()
    assert info.tolist() == [1, 3, 0, 24, 0, -1, 1, 2, 0, 2, 3, -1]
    assert manager.get_elastic_info().data_ptr() == address


@pytest.mark.parametrize("instruction", ["retry", "scale_down"])
def test_mega_moe_retry_synchronizes_before_leaving_quarantine(instruction):
    sentinel = object.__new__(WorkerSentinel)
    sentinel.worker = SimpleNamespace(vllm_config=object(), rank=0)
    sentinel._requires_restart = False
    sentinel.worker_faulted = True
    sentinel.reset_device = Mock()
    sentinel._agree_retry_and_release_transfers = Mock(return_value=(False, ([], []), True))
    sentinel._restore_after_retry = Mock()
    request = SimpleNamespace(request_id="recovery-test", instruction=instruction)

    def synchronize_while_quarantined():
        retry.assert_called_once_with(request)
        assert sentinel.worker_faulted

    with (
        patch.object(sentinel_module, "use_cann_megamoe", return_value=True),
        patch.object(sentinel_module.GPUWorkerSentinel, "retry") as retry,
        patch.object(torch.npu, "synchronize", side_effect=synchronize_while_quarantined) as synchronize,
    ):
        sentinel.retry(request)

    sentinel.reset_device.assert_called_once_with()
    synchronize.assert_called_once_with()
    assert not sentinel.worker_faulted


@pytest.mark.parametrize("mega_moe", [False, True])
def test_scale_down_uses_backend_specific_physical_expert_ids(mega_moe):
    # A middle rank dies, so surviving expert IDs differ between the backends.
    table = torch.tensor([[0], [8], [12]], dtype=torch.int32)
    layer = SimpleNamespace(eplb_state=SimpleNamespace(expert_replica_routing_table=table))
    state = SimpleNamespace(
        physical_to_logical_map=torch.empty(1, 16),
        logical_replica_count=torch.empty(1, 3),
        model=SimpleNamespace(moe_layers=[layer]),
        _commit_eplb_maps=Mock(),
    )
    sentinel = object.__new__(WorkerSentinel)
    model_config, load_config = object(), object()
    manager = SimpleNamespace(
        has_mega_moe_buffer=mega_moe,
        orig_to_dense_rank_table=lambda: torch.tensor([0, -1, 1, 2], dtype=torch.int32),
    )
    with (
        patch.object(sentinel_module, "mark_dead_expert_slots_inplace"),
        patch.object(sentinel_module, "redistribute_expert_placement", return_value={(0, 1)}),
        patch("vllm.distributed.eplb.eplb_state._commit_eplb_maps", create=True),
        patch.object(sentinel_module, "reload_experts_from_disk") as reload_experts,
        patch.object(sentinel_module, "refresh_model_routing_tables"),
        patch.object(sentinel_module, "get_ep_group", return_value=SimpleNamespace(world_size=4)),
        patch.object(sentinel_module, "get_ep_all2all_manager", return_value=manager),
    ):
        sentinel._redistribute_model(state.model, state, model_config, load_config, {1})

    reload_experts.assert_called_once_with(state.model, [layer], model_config, load_config, {(0, 1)})
    assert table.flatten().tolist() == ([0, 8, 12] if mega_moe else [0, 4, 8])


def test_w8a8_reload_writes_fused_scales_in_place():
    layer = torch.nn.Module()
    layer.quant_method = object.__new__(AscendW8A8DynamicFusedMoEMethod)
    layer.moe_config = SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_rank=0, tp_size=1))
    storage = {
        "w13_weight": torch.zeros(2, 3, 4, dtype=torch.int8),
        "w2_weight": torch.zeros(2, 2, 3, dtype=torch.int8),
        "w13_weight_scale_fp32": torch.zeros(2, 4),
        "w2_weight_scale": torch.zeros(2, 3),
        "fused_w1_scale": torch.full((2, 4), -1, dtype=torch.int64),
        "fused_w2_scale": torch.full((2, 3), -1, dtype=torch.int64),
    }
    for name, tensor in storage.items():
        setattr(layer, f"{name}_list", list(tensor.unbind(0)))

    checkpoint = {
        "gate_proj.weight": torch.ones(2, 3, dtype=torch.int8),
        "up_proj.weight": torch.ones(2, 3, dtype=torch.int8),
        "down_proj.weight": torch.ones(3, 2, dtype=torch.int8),
        "gate_proj.weight_scale": torch.tensor([[0.25], [0.5]]),
        "up_proj.weight_scale": torch.tensor([[0.75], [1.0]]),
        "down_proj.weight_scale": torch.tensor([[1.25], [1.5], [1.75]]),
    }
    fused_scales = {
        "fused_w1_scale": torch.cat([checkpoint["gate_proj.weight_scale"], checkpoint["up_proj.weight_scale"]]),
        "fused_w2_scale": checkpoint["down_proj.weight_scale"],
    }
    addresses = {name: getattr(layer, f"{name}_list")[0].data_ptr() for name in fused_scales}
    with (
        patch(
            "vllm_ascend.worker.sentinel.eplb_quant_schemes.torch_npu.npu_format_cast",
            side_effect=lambda weight, _: weight,
        ),
        patch.object(torch.npu, "synchronize"),
    ):
        assert _reload_local_expert_slots([layer], {(0, 0): 0}, {(0, 0): checkpoint}) == 1

    for name, expected in fused_scales.items():
        slot_list = getattr(layer, f"{name}_list")
        target = slot_list[0]
        torch.testing.assert_close(target, scale_from_float_to_int64(expected))
        assert target.data_ptr() == addresses[name]
        assert (slot_list[1] == -1).all()
