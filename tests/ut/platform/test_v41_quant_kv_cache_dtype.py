# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Startup guard coverage for quantised KV cache dtypes on the V4.1 DSA path."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_ascend import platform
from vllm_ascend.core.kv_cache_dtype_handlers import INT8_SWA_BF16
from vllm_ascend.device.hardware_profile import HardwareCapability

PROFILE_PATCH = "vllm_ascend.platform.get_current_hardware_profile"


def _config(cache_dtype, model_type="deepseek_v41"):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )


def _profile(*capabilities):
    profile = MagicMock()
    granted = frozenset(capabilities)
    profile.supports.side_effect = lambda capability: capability in granted
    return profile


@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16", "turboquant_4bit_nc", INT8_SWA_BF16])
def test_unquantised_and_supported_dtypes_pass(cache_dtype):
    with patch(PROFILE_PATCH, return_value=_profile()):
        platform._validate_v41_quant_kv_cache_dtype(_config(cache_dtype))


@pytest.mark.parametrize("cache_dtype", ["int8", "fp8"])
def test_rejects_quantised_dtype_without_hardware_support(cache_dtype):
    with (
        patch(PROFILE_PATCH, return_value=_profile()),
        pytest.raises(ValueError, match="aclnnSparseFlashMla"),
    ):
        platform._validate_v41_quant_kv_cache_dtype(_config(cache_dtype))


def test_error_names_the_requested_dtype_and_a_real_exit():
    with patch(PROFILE_PATCH, return_value=_profile()), pytest.raises(ValueError) as excinfo:
        platform._validate_v41_quant_kv_cache_dtype(_config("int8"))

    message = str(excinfo.value)
    assert "--kv-cache-dtype int8" in message
    assert f"--kv-cache-dtype {INT8_SWA_BF16}" in message
    # The DSA path never reads cache_config.kv_cache_dtype_skip_layers, so the
    # guard must not advertise it as an exit.
    assert "kv-cache-dtype-skip-layers" not in message


@pytest.mark.parametrize(
    "capability",
    [HardwareCapability.NATIVE_INT8_SPARSE, HardwareCapability.DSV4_COMPRESSED_CACHE],
)
def test_hardware_with_a_quantised_path_is_untouched(capability):
    with patch(PROFILE_PATCH, return_value=_profile(capability)):
        platform._validate_v41_quant_kv_cache_dtype(_config("int8"))


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v3", "qwen3"])
def test_other_models_are_untouched(model_type):
    with patch(PROFILE_PATCH, return_value=_profile()):
        platform._validate_v41_quant_kv_cache_dtype(_config("int8", model_type=model_type))
