# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm import triton_utils

from vllm_ascend.device import device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.inkling2_mini import (
    configure_inkling2_mini,
    get_model_graph_replay_context,
    get_model_kv_cache_allocator,
    get_model_load_context,
)


def test_other_model_keeps_default_runtime():
    spec = SimpleNamespace(method="eagle", num_speculative_tokens=2, enforce_eager=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="inkling2")),
        speculative_config=spec,
    )
    with patch.object(device_config, "get_device_config") as get_device:
        configure_inkling2_mini(config)
    get_device.assert_not_called()
    assert not spec.enforce_eager
    assert get_model_kv_cache_allocator(config) is None
    assert get_model_graph_replay_context(config) is nullcontext
    assert isinstance(get_model_load_context(config), nullcontext)


@pytest.mark.parametrize(
    ("device_type", "has_triton", "method", "tp_size", "error"),
    [
        (AscendDeviceType.A5, True, "dspark", 1, None),
        (AscendDeviceType.A3, True, None, 1, "requires Ascend A5"),
        (AscendDeviceType.A5, False, None, 1, "requires Triton"),
        (AscendDeviceType.A5, True, "eagle", 1, "supports DSpark"),
        (AscendDeviceType.A5, True, "dspark", 2, "only tensor parallel size 1"),
    ],
)
def test_inkling2_mini_config(device_type, has_triton, method, tp_size, error):
    spec = None
    if method is not None:
        spec = SimpleNamespace(method=method, enforce_eager=False)
    config = mini_config(spec, tp_size)
    with (
        patch.object(device_config, "get_device_config", return_value=SimpleNamespace(_device_type=device_type)),
        patch.object(triton_utils, "HAS_TRITON", has_triton),
    ):
        if error is None:
            configure_inkling2_mini(config)
            assert spec.enforce_eager
        else:
            with pytest.raises(ValueError, match=error):
                configure_inkling2_mini(config)


def mini_config(spec=None, tp_size=1):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="inkling2_loop")),
        speculative_config=spec,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        compilation_config=SimpleNamespace(cudagraph_mm_encoder=False),
        lora_config=None,
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
    )


@pytest.mark.parametrize("option", ["cudagraph_mm_encoder", "LoRA", "enable_return_routed_experts"])
def test_unsupported_options_without_speculation(option):
    config = mini_config()
    config.compilation_config.cudagraph_mm_encoder = option == "cudagraph_mm_encoder"
    config.lora_config = object() if option == "LoRA" else None
    config.aux_output_config.enable_return_routed_experts = option == "enable_return_routed_experts"
    with (
        patch.object(device_config, "is_950", return_value=True),
        patch.object(triton_utils, "HAS_TRITON", True),
        pytest.raises(ValueError, match=option),
    ):
        configure_inkling2_mini(config)
