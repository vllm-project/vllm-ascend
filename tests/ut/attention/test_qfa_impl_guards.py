# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Startup guard coverage for the QFA INT8 backend (review findings)."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import AscendQFA3Int8Impl, qfa_int8_cache_spec
from vllm_ascend.quantization.methods.kv_cache.kv_c8 import AscendQFAKVCacheAttentionMethod

PROFILE_PATCH = "vllm_ascend.attention.attention_int8_gqa.get_current_hardware_profile"


def _profile(supported: bool):
    profile = MagicMock()
    profile.supports.return_value = supported
    return profile


def _impl_with(vllm_config):
    # object.__new__ bypasses the full backend __init__ (NPU-bound); the
    # guards only read vllm_config, mirroring the mxfp ut pattern.
    impl = object.__new__(AscendQFA3Int8Impl)
    impl.vllm_config = vllm_config
    return impl


def _config(pcp=1, skip_layers=()):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=list(skip_layers)),
    )


def test_supported_config_passes():
    with patch(PROFILE_PATCH, return_value=_profile(True)):
        _impl_with(_config())._validate_supported_config()


def test_rejects_prefill_context_parallelism():
    with (
        patch(PROFILE_PATCH, return_value=_profile(True)),
        pytest.raises(NotImplementedError, match="prefill context parallelism"),
    ):
        _impl_with(_config(pcp=2))._validate_supported_config()


def test_rejects_skip_layers():
    with (
        patch(PROFILE_PATCH, return_value=_profile(True)),
        pytest.raises(NotImplementedError, match="skip-layers"),
    ):
        _impl_with(_config(skip_layers=["model.layers.3.self_attn"]))._validate_supported_config()


def test_rejects_unsupported_device():
    with (
        patch(PROFILE_PATCH, return_value=_profile(False)),
        pytest.raises(NotImplementedError, match="A2/A3 hardware"),
    ):
        _impl_with(_config())._validate_supported_config()


@dataclass
class _Spec:
    num_kv_heads: int
    block_size: int
    head_size: int
    dtype: torch.dtype = torch.bfloat16
    state_content_bytes: int = 0


def test_cache_spec_pow2_geometry_passes():
    spec = qfa_int8_cache_spec(_Spec(num_kv_heads=4, block_size=128, head_size=256))
    assert spec.dtype == torch.int8
    assert spec.state_content_bytes > 0


def test_cache_spec_rejects_non_pow2_heads_at_planning():
    with pytest.raises(ValueError, match="power-of-two"):
        qfa_int8_cache_spec(_Spec(num_kv_heads=6, block_size=128, head_size=256))


def test_cache_spec_rejects_non_pow2_head_size_at_planning():
    # D192 is six 32-byte fragments: the packet planner used to accept it and
    # the scatter wrappers rejected it only at the first cache write (review
    # finding); planning now fails fast.
    with pytest.raises(ValueError, match="power-of-two"):
        qfa_int8_cache_spec(_Spec(num_kv_heads=4, block_size=128, head_size=192))


def test_cache_spec_rejects_head_size_not_a_multiple_of_32():
    with pytest.raises(ValueError, match="multiple-of-32"):
        qfa_int8_cache_spec(_Spec(num_kv_heads=4, block_size=128, head_size=130))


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


@pytest.mark.parametrize("case", ["shared", "no_kv", "fp16", "disabled", "block_size", "strided"])
def test_qfa_fallback_preserves_cache_ownership(case):
    impl = _impl_with(_config())
    impl._fused_quant_cache = case != "disabled"
    impl.kv_sharing_target_layer_name = "layer.0" if case == "shared" else None
    impl.reshape_and_cache = MagicMock()
    q = torch.empty(4, 16, 256, dtype=torch.float16 if case == "fp16" else torch.bfloat16)
    k = torch.empty(4, 1, 256, dtype=q.dtype)
    if case == "strided":
        k = torch.empty(4, 1, 512, dtype=q.dtype)[:, :, ::2]
    if case == "no_kv":
        k = None
    cache = torch.empty(2, 1, 8, 64 if case == "block_size" else 128, 32, dtype=torch.int8)
    scales = torch.arange(64, dtype=torch.float32).view(4, 16)
    with patch("vllm_ascend.attention.attention_int8_gqa.torch_npu.npu_dynamic_quant", return_value=(q, scales)):
        _, descale = impl._prepare_qfa_inputs(
            q, k, k, (cache, None, cache), SimpleNamespace(num_actual_tokens=4), None, None
        )
    assert torch.equal(descale, scales.T)
    assert descale.is_contiguous()
    assert impl.reshape_and_cache.call_count == int(case not in ("shared", "no_kv"))
