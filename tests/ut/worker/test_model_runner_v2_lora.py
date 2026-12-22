# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.lora.layers import LoRAMappingType
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.worker.v2 import model_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def test_union_activation_and_local_mapping_share_upstream_lru_manager():
    # Exercise the real mixin, worker activation and mapping entry points.
    # Replace checkpoint I/O and model weights with two resident CPU slots.
    runner = object.__new__(NPUModelRunner)
    manager = object.__new__(LRUCacheWorkerLoRAManager)
    manager.device = torch.device("cpu")
    manager._adapter_manager = SimpleNamespace(
        lora_slots=2,
        lora_index_to_id=[11, 22],
        set_adapter_mapping=Mock(),
        supports_mm=True,
        supports_tower_connector_lora=True,
    )
    manager.add_adapter = Mock()
    runner.lora_manager = manager
    local = LoRARequest("A", 11, "/a", load_inplace=True)
    remote = LoRARequest("B", 22, "/b")
    coordinator = model_runner.MoELoRACoordinator(manager, [], None)
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    with (
        patch.object(GPUModelRunner, "load_lora_model", return_value=Mock()),
        patch.object(model_runner.MoELoRACoordinator, "from_model", return_value=coordinator),
    ):
        runner.load_lora_model(Mock(), config, manager.device)
    with patch.object(coordinator, "_gather", side_effect=lambda value: [value]):
        coordinator.synchronize({local, remote})
    with patch.object(coordinator, "_refresh_slot_ids", wraps=coordinator._refresh_slot_ids) as refresh:
        runner._set_active_loras((11,), (11, 0), {local})
        # Tower and connector bypass _set_active_loras and call the worker manager directly.
        state = LoraState(1)
        state.add_request("image", 0, local)
        feature = SimpleNamespace(
            modality="image", identifier="img", data={}, mm_position=SimpleNamespace(get_num_embeds=lambda: 1)
        )
        set_active_mm_loras(
            model=SimpleNamespace(
                get_mm_lora_token_counts=lambda **kwargs: (4, 2),
                get_mm_mapping=lambda: SimpleNamespace(connector=["connector"]),
            ),
            lora_manager=runner.lora_manager,
            encoder_cache=SimpleNamespace(mm_features={"image": [feature]}, encoder_outputs={}),
            req_id_to_index={"image": 0},
            lora_state=state,
            scheduled_encoder_inputs={"image": [0]},
        )
        assert {call.args[0] for call in manager.add_adapter.call_args_list} == {local, remote}
        assert manager.add_adapter.call_count == 2
        mappings = [call.args[0] for call in manager._adapter_manager.set_adapter_mapping.call_args_list]
        assert [(m.type, m.index_mapping, m.prompt_mapping) for m in mappings] == [
            (LoRAMappingType.LANGUAGE, (11, 0), (11,)),
            (LoRAMappingType.TOWER, (11,) * 4, (11,)),
            (LoRAMappingType.CONNECTOR, (11,) * 2, (11,)),
        ]
        assert coordinator.slot_ids.tolist() == [11, 22]
        # Reject unexpected IDs and same-ID replacements before changing any mapping.
        for request in (LoRARequest("C", 33, "/c"), LoRARequest("A", 11, "/other", load_inplace=True)):
            with pytest.raises(ValueError, match="synchronized MoE adapters"):
                runner.lora_manager.set_active_adapters({request}, mappings[1])
        assert manager.add_adapter.call_count == 2
        assert manager._adapter_manager.set_adapter_mapping.call_count == 3
        refresh.assert_not_called()
        coordinator.finish_step()
        # Capture/dummy activation outside execute_model retains upstream loading.
        runner._set_active_loras((11,), (11,), {local})
        assert manager.add_adapter.call_count == 3
        refresh.assert_called_once()


@pytest.mark.parametrize("dummy_run", [False, True])
def test_real_and_idle_dp_forward_synchronize_once(dummy_run):
    runner = object.__new__(NPUModelRunner)
    coordinator = Mock(spec=model_runner.MoELoRACoordinator)
    runner._moe_lora_coordinator = coordinator
    runner.lora_state = LoraState(3)
    runner.lora_state.add_request("request-a", 0, LoRARequest("A", 11, "/a"))
    runner.lora_state.add_request("reload-a", 1, LoRARequest("A", 11, "/a", load_inplace=True))
    runner.lora_state.add_request("unscheduled", 2, LoRARequest("B", 22, "/b"))
    runner.pcp_manager = None
    runner._target_uses_flashmla = False
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"request-a": 1, "reload-a": 1, "base": 1})
    with (
        patch.object(GPUModelRunner, "gather_batch_req_state", return_value=(None, None)),
        patch.object(model_runner.expert_offload, "prepare_batch"),
    ):
        runner.gather_batch_req_state(scheduler_output, dummy_run)
    coordinator.synchronize.assert_called_once()
    requests = coordinator.synchronize.call_args.args[0]
    assert [(r.lora_int_id, r.load_inplace) for r in requests] == ([] if dummy_run else [(11, False), (11, True)])


def test_model_loading_delegates_to_upstream_before_coordinator_binding():
    original_model = torch.nn.Linear(2, 2)
    wrapped_model = torch.nn.Sequential(original_model)
    runner = object.__new__(NPUModelRunner)
    manager = Mock(spec=LRUCacheWorkerLoRAManager)
    runner.lora_manager = manager
    config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=2))
    device = torch.device("cpu")
    with (
        patch.object(GPUModelRunner, "load_lora_model", return_value=wrapped_model) as load,
        patch.object(model_runner.MoELoRACoordinator, "from_model", return_value=None) as bind,
    ):
        assert runner.load_lora_model(original_model, config, device) is wrapped_model
    load.assert_called_once_with(original_model, config, device)
    bind.assert_called_once_with(wrapped_model, manager, dp_size=2)
    assert runner.lora_manager is manager
    assert runner._moe_lora_coordinator is bind.return_value
