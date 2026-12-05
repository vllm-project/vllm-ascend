# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Startup guard coverage for the QFA INT8 backend (review findings)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    QFA_INT8_MAX_SEQS_PER_CALL,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.quantization.methods.kv_cache.kv_c8 import AscendQFAKVCacheAttentionMethod

DEVICE_PATCH = "vllm_ascend.attention.attention_int8_gqa.get_ascend_device_type"


def _impl_with(vllm_config):
    # object.__new__ bypasses the full backend __init__ (NPU-bound); the
    # guards only read vllm_config, mirroring the mxfp ut pattern.
    impl = object.__new__(AscendQFA3Int8Impl)
    impl.vllm_config = vllm_config
    return impl


def _config(pcp=1, skip_layers=(), max_num_seqs=256):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=list(skip_layers)),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


def test_supported_config_passes():
    with patch(DEVICE_PATCH, return_value=AscendDeviceType.A3):
        _impl_with(_config())._validate_supported_config()


def test_rejects_prefill_context_parallelism():
    with patch(DEVICE_PATCH, return_value=AscendDeviceType.A3):
        with pytest.raises(NotImplementedError, match="prefill context parallelism"):
            _impl_with(_config(pcp=2))._validate_supported_config()


def test_rejects_skip_layers():
    with patch(DEVICE_PATCH, return_value=AscendDeviceType.A3):
        with pytest.raises(NotImplementedError, match="skip-layers"):
            _impl_with(_config(skip_layers=["model.layers.3.self_attn"]))._validate_supported_config()


def test_rejects_unsupported_device():
    with patch(DEVICE_PATCH, return_value=AscendDeviceType.A5):
        with pytest.raises(NotImplementedError, match="A2/A3 hardware"):
            _impl_with(_config())._validate_supported_config()


def test_rejects_max_seqs_over_operator_contract():
    with patch(DEVICE_PATCH, return_value=AscendDeviceType.A3):
        with pytest.raises(ValueError, match=str(QFA_INT8_MAX_SEQS_PER_CALL)):
            _impl_with(_config(max_num_seqs=512))._validate_supported_config()


class _Layer(torch.nn.Module):
    def __init__(self, num_kv_heads: int):
        super().__init__()
        self.num_kv_heads = num_kv_heads


def test_v_cache_scale_parameter_is_fp32():
    method = AscendQFAKVCacheAttentionMethod()
    layer = _Layer(4)
    method.create_weights(layer)
    assert layer.v_cache_scale.dtype == torch.float32


def test_v_cache_scale_keeps_fp32_calibration_bits():
    # A BF16 parameter would round 0.1 to 0.10009765625 on load, and the
    # lost bits could not be recovered by the later FP32 cast.
    method = AscendQFAKVCacheAttentionMethod()
    layer = _Layer(4)
    method.create_weights(layer)
    calibrated = torch.full((4,), 0.1, dtype=torch.float32)
    layer.v_cache_scale.weight_loader(layer.v_cache_scale, calibrated)
    assert layer.v_cache_scale.dtype == torch.float32
    assert torch.equal(layer.v_cache_scale.data, calibrated)
