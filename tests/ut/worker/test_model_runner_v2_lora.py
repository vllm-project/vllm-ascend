# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import pytest
import torch
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.worker.v2 import model_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def test_union_activation_and_local_mapping_share_upstream_lru_manager():
    # Exercise the real mixin, worker activation and mapping entry points.
    # Replace checkpoint I/O and model weights with two resident CPU slots.
    runner = object.__new__(NPUModelRunner)
    manager = object.__new__(LRUCacheWorkerLoRAManager)
    manager.device = torch.device("cpu")
    manager._adapter_manager = SimpleNamespace(lora_slots=2, lora_index_to_id=[11, 22], set_adapter_mapping=Mock())
    manager.add_adapter = Mock()
    runner.lora_manager = manager
    local = LoRARequest("A", 11, "/a", load_inplace=True)
    remote = LoRARequest("B", 22, "/b")
    coordinator = model_runner.MoELoRACoordinator(manager, [], None)
    runner._moe_lora_coordinator = coordinator
    with patch.object(coordinator, "_gather", side_effect=[[[local], [remote]], [None, None]]):
        coordinator.synchronize({local})
    with patch.object(coordinator, "_refresh_slot_ids", wraps=coordinator._refresh_slot_ids) as refresh:
        runner._set_active_loras((11,), (11, 0), {local})
        assert {call.args[0] for call in manager.add_adapter.call_args_list} == {local, remote}
        assert manager.add_adapter.call_count == 2
        mapping = manager._adapter_manager.set_adapter_mapping.call_args.args[0]
        assert mapping.index_mapping == (11, 0) and mapping.prompt_mapping == (11,)
        refresh.assert_not_called()
        coordinator.finish_step()
        # Capture/dummy activation outside execute_model retains upstream loading.
        runner._set_active_loras((11,), (11,), {local})
        assert manager.add_adapter.call_count == 3
        refresh.assert_called_once()


@pytest.mark.parametrize("dummy_run", [False, True])
def test_real_and_idle_dp_forward_synchronize_once(dummy_run):
    runner = object.__new__(NPUModelRunner)
    runner._moe_lora_coordinator = SimpleNamespace(synchronize=Mock())
    runner.lora_state = create_autospec(LoraState, instance=True)
    runner.lora_state.get_activate_loras.return_value = {"adapter-a"}
    runner.pcp_manager = None
    runner._target_uses_flashmla = False
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"request-a": 1})
    with (
        patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(None, None)),
        patch.object(model_runner.expert_offload, "prepare_batch"),
    ):
        runner.gather_batch_req_state(scheduler_output, dummy_run)
    runner._moe_lora_coordinator.synchronize.assert_called_once_with(set() if dummy_run else {"adapter-a"})


def test_model_loading_delegates_to_upstream_before_coordinator_binding():
    original_model = torch.nn.Linear(2, 2)
    wrapped_model = torch.nn.Sequential(original_model)
    runner = object.__new__(NPUModelRunner)
    runner.lora_manager = object()
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    device = torch.device("cpu")
    with (
        patch.object(GPUModelRunner, "load_lora_model", return_value=wrapped_model) as load,
        patch.object(model_runner.MoELoRACoordinator, "from_model") as bind,
    ):
        assert runner.load_lora_model(original_model, config, device) is wrapped_model
    load.assert_called_once_with(original_model, config, device)
    bind.assert_called_once_with(wrapped_model, runner.lora_manager, dp_size=2)
    assert runner._moe_lora_coordinator is bind.return_value
