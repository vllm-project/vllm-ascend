# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from vllm.lora.model_manager import DEFAULT_LANGUAGE_WRAPPER_KEY, AdapterLRUCache, LRUCacheLoRAModelManager
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def test_resident_adapter_survives_padded_idle_step():
    config = SimpleNamespace(max_loras=1, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.float32)
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A3),
        ),
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch("vllm.lora.punica_wrapper.utils.async_tensor_h2d", torch.tensor),
    ):
        wrapper = PunicaWrapperNPU(4, 4, torch.device("cpu"), lora_config=config)
        _check_idle_transition(wrapper, config)


def _check_idle_transition(wrapper, config):
    # Start after loading a real request into slot 0. Its ID differs from the warmup ID.
    request = LoRARequest("resident", 7, "/unused")
    adapter = SimpleNamespace(a=torch.tensor([[[[1.0, 2.0]]]]), b=torch.tensor([[[[2.0], [-1.0]]]]))
    manager = LRUCacheLoRAModelManager.__new__(LRUCacheLoRAModelManager)
    manager.lora_config = config
    manager.supports_mm = False
    manager.vocab_size = 32
    manager._classification_head = None
    manager._last_mapping = manager._last_slot_layout = None
    manager.punica_wrapper_mapping = {DEFAULT_LANGUAGE_WRAPPER_KEY: wrapper}
    manager.lora_index_to_id = [request.lora_int_id]
    manager._registered_adapters = AdapterLRUCache(1, manager.deactivate_adapter)
    manager._active_adapters = AdapterLRUCache(1, manager._deactivate_adapter)
    manager._registered_adapters[request.lora_int_id] = adapter
    manager._active_adapters[request.lora_int_id] = None

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.pcp_manager = None
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.block_tables = Mock(slot_mappings=torch.zeros(1, 4))
    runner.lora_manager = LRUCacheWorkerLoRAManager.__new__(LRUCacheWorkerLoRAManager)
    runner.lora_manager._adapter_manager = manager
    runner.lora_manager._load_adapter = Mock(side_effect=AssertionError("unexpected adapter reload"))

    def project():
        # Exercise the single-slot matmul directly, bypassing the Python no_lora shortcut
        # as a captured graph would. Stale mask rows would add a visible delta here.
        y = torch.ones(4, 2)
        x = torch.tensor([[1.0, 2.0]]).repeat(4, 1)
        wrapper._lora_linear_matmul(y, x, [adapter.a], [adapter.b], 1.0, [2], None, None, True)
        return y

    def activate():
        runner._set_active_loras((7,), (7,) * 4, {request})
        assert manager.get_adapter(7) is adapter
        assert manager.lora_index_to_id == [7]
        torch.testing.assert_close(project(), torch.tensor([[11.0, -4.0]]).repeat(4, 1))

    activate()
    mask = wrapper._single_lora_mask
    batch = SimpleNamespace(num_reqs=1, num_reqs_after_padding=1, num_tokens=1, num_tokens_after_padding=4)
    with (
        runner._idle_lora_scope(True),
        runner.maybe_dummy_run_with_lora(config, np.array([1]), None, num_active_loras=1),
    ):
        runner.prepare_dummy_attn(batch)
        assert wrapper._single_lora_mask is mask
        assert wrapper.token_lora_indices.tolist() == [-1] * 4
        torch.testing.assert_close(project(), torch.ones(4, 2))

    assert manager.get_adapter(7) is adapter
    assert manager.lora_index_to_id == [7]
    activate()
    assert wrapper._single_lora_mask is mask
