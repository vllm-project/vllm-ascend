# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager


def test_hidden_state_slots_use_only_the_restored_global_batch():
    manager = object.__new__(AscendPCPManager)
    batch = SimpleNamespace(num_tokens_after_padding=3)
    manager._sampling_global_batch = batch
    manager._global_batch_slot_mappings = torch.tensor([[10, 11, 12, -1], [20, 21, 22, -1]])

    assert manager.hidden_state_slots(SimpleNamespace(num_tokens_after_padding=3)) is None
    torch.testing.assert_close(manager.hidden_state_slots(batch), torch.tensor([[10, 11, 12], [20, 21, 22]]))


def _hidden_state_extraction_config():
    config = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            hf_text_config=SimpleNamespace(model_type="qwen3"),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
    )
    config.speculative_config = SimpleNamespace(method="extract_hidden_states")
    config.cache_config = SimpleNamespace(enable_prefix_caching=False)
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="ExampleHiddenStatesConnector",
        kv_connector_module_path=None,
        kv_role="kv_producer",
    )

    return config


def test_validate_config_allows_hidden_state_extraction_with_pcp():
    AscendPCPManager.validate_config(_hidden_state_extraction_config(), supports_mm_inputs=False)


@pytest.mark.parametrize(
    ("section", "field", "value", "diagnostic"),
    [
        ("parallel_config", "prefill_context_parallel_size", 4, "prefill_context_parallel_size=4"),
        ("cache_config", "enable_prefix_caching", True, "enable_prefix_caching=True"),
        (
            "kv_transfer_config",
            "kv_connector_module_path",
            "custom_connector",
            "kv_connector_module_path=custom_connector",
        ),
    ],
)
def test_validate_config_reports_hidden_state_extraction_mismatches(section, field, value, diagnostic):
    config = _hidden_state_extraction_config()
    setattr(getattr(config, section), field, value)
    with pytest.raises(NotImplementedError, match=diagnostic):
        AscendPCPManager.validate_config(config, supports_mm_inputs=False)


def test_validate_config_requires_hidden_state_file_connector():
    config = _hidden_state_extraction_config()
    config.kv_transfer_config = None
    with pytest.raises(NotImplementedError, match="kv_connector=None .*kv_role=None"):
        AscendPCPManager.validate_config(config, supports_mm_inputs=False)
