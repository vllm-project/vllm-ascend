# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm import triton_utils

from vllm_ascend.device import device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.inkling2_mini import configure_inkling2_mini


@pytest.mark.parametrize("model_type", ["inkling2", "qwen3"])
def test_other_model_config_is_unchanged(model_type):
    spec = SimpleNamespace(method="eagle", num_speculative_tokens=2, enforce_eager=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        speculative_config=spec,
    )
    with patch.object(device_config, "get_device_config") as get_device:
        configure_inkling2_mini(config)
    get_device.assert_not_called()
    assert not spec.enforce_eager


@pytest.mark.parametrize(
    ("device_type", "has_triton", "method", "draft_tokens", "tp_size", "error"),
    [
        (AscendDeviceType.A5, True, None, 0, 8, None),
        (AscendDeviceType.A5, True, "dspark", 7, 1, None),
        (AscendDeviceType.A3, True, None, 0, 1, "requires Ascend A5"),
        (AscendDeviceType.A5, False, None, 0, 1, "requires Triton"),
        (AscendDeviceType.A5, True, "eagle", 7, 1, "bundled seven-token DSpark"),
        (AscendDeviceType.A5, True, "dspark", 6, 1, "bundled seven-token DSpark"),
        (AscendDeviceType.A5, True, "dspark", 7, 2, "requires tensor parallel size 1"),
    ],
)
def test_inkling2_mini_config(device_type, has_triton, method, draft_tokens, tp_size, error):
    spec = None
    if method is not None:
        spec = SimpleNamespace(method=method, num_speculative_tokens=draft_tokens, enforce_eager=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="inkling2_loop")),
        speculative_config=spec,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )
    with (
        patch.object(device_config, "get_device_config", return_value=SimpleNamespace(_device_type=device_type)),
        patch.object(triton_utils, "HAS_TRITON", has_triton),
    ):
        if error is None:
            configure_inkling2_mini(config)
            if spec is not None:
                assert spec.enforce_eager
        else:
            with pytest.raises(ValueError, match=error):
                configure_inkling2_mini(config)
            if spec is not None:
                assert not spec.enforce_eager


def test_runtime_hooks_default():
    from contextlib import nullcontext

    from vllm_ascend.model_executor.runtime_hooks import (
        get_model_graph_replay_context,
        get_model_kv_cache_allocator,
        get_model_load_context,
    )

    config = SimpleNamespace(model_config=None)
    assert get_model_kv_cache_allocator(config) is None
    assert get_model_graph_replay_context(config) is nullcontext
    assert isinstance(get_model_load_context(config), nullcontext)
