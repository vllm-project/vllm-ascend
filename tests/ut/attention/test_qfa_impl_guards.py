# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Startup guard coverage for the QFA INT8 backend (review findings)."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    qfa_int8_cache_spec,
    qfa_int8_page_size_bytes,
    qfa_int8_paged_cache_views,
)
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionBackendImpl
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


@pytest.mark.parametrize("tag", ["dflash_head", "dspark_head"])
def test_replicated_draft_allows_physical_pcp(tag):
    from vllm.compilation.backends import set_model_tag

    impl = _impl_with(_config(pcp=4))
    with set_model_tag(tag), patch(PROFILE_PATCH, return_value=_profile(True)):
        impl._validate_supported_config()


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


@pytest.mark.parametrize(
    ("num_kv_heads", "head_size", "match"),
    [
        (6, 256, "power-of-two"),
        # D192 is six 32-byte fragments: the packet planner used to accept it
        # and the scatter wrappers rejected it only at the first cache write
        # (review finding); planning now fails fast.
        (4, 192, "power-of-two"),
        (4, 130, "multiple-of-32"),
    ],
)
def test_cache_spec_rejects_invalid_geometry_at_planning(num_kv_heads, head_size, match):
    with pytest.raises(ValueError, match=match):
        qfa_int8_cache_spec(_Spec(num_kv_heads=num_kv_heads, block_size=128, head_size=head_size))


class _Layer(torch.nn.Module):
    def __init__(self, num_kv_heads: int):
        super().__init__()
        self.num_kv_heads = num_kv_heads


@pytest.mark.parametrize(
    "cache_dtype,expected_impl", [("auto", AscendAttentionBackendImpl), ("int8", AscendQFA3Int8Impl)]
)
def test_qfa_recipe_selects_impl_without_replacing_backend(cache_dtype, expected_impl):
    config = _config()
    config.cache_config.cache_dtype = cache_dtype
    config.quant_config = SimpleNamespace(enable_qfa_int8_quant=True)
    method = AscendQFAKVCacheAttentionMethod()
    layer = _Layer(4)
    layer.attn_backend = AscendAttentionBackend
    with patch("vllm_ascend.attention.attention_v1.get_current_vllm_config_or_none", return_value=config):
        layer.impl = object.__new__(layer.attn_backend.get_impl_cls())
    method.create_weights(layer)
    assert layer.attn_backend is AscendAttentionBackend
    assert type(layer.impl) is expected_impl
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


@pytest.mark.parametrize("soc,enabled", [("Ascend910C", True), ("Ascend910B", False)])
def test_qfa_triton_writer_is_a3_only(soc, enabled):
    wheel = SimpleNamespace(current_hardware=lambda: SimpleNamespace(soc_model=soc))
    with patch.dict(sys.modules, {"flashinfer": wheel}):
        assert AscendQFA3Int8Impl._has_fused_quant_cache() is enabled


@pytest.mark.parametrize("case", ["shared", "no_kv", "disabled"])
def test_qfa_fallback_preserves_cache_ownership(case):
    impl = _impl_with(_config())
    impl._fused_quant_cache = case != "disabled"
    impl.kv_sharing_target_layer_name = "layer.0" if case == "shared" else None
    impl.reshape_and_cache = MagicMock()
    q = torch.empty(4, 16, 256, dtype=torch.bfloat16)
    k = torch.empty(4, 1, 256, dtype=q.dtype)
    if case == "no_kv":
        k = None
    cache = torch.empty(2, 1, 8, 128, 32, dtype=torch.int8)
    scales = torch.arange(64, dtype=torch.float32).view(4, 16)
    module = "vllm_ascend.attention.attention_int8_gqa"
    with patch(f"{module}.torch_npu.npu_dynamic_quant", return_value=(q, scales)):
        _, descale = impl._prepare_qfa_inputs(
            q, k, k, (cache, None, cache), SimpleNamespace(num_actual_tokens=4), None, None
        )
    assert torch.equal(descale, scales.T)
    assert descale.is_contiguous()
    assert impl.reshape_and_cache.call_count == int(case not in ("shared", "no_kv"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("heads,kv_heads,dim,block_size", [(1, 1, 32, 17), (6, 2, 128, 64), (12, 4, 512, 256)])
def test_qfa_fusion_uses_packet_geometry(heads, kv_heads, dim, block_size, dtype):
    impl = _impl_with(_config())
    impl.num_heads, impl.num_kv_heads, impl.head_size = heads, kv_heads, dim
    impl.kv_sharing_target_layer_name = None
    module = "vllm_ascend.attention.attention_int8_gqa"
    packed = torch.empty(2, heads + 2 * kv_heads, dim, dtype=dtype)
    q, k, v = packed.split([heads, kv_heads, kv_heads], dim=1)
    raw = torch.empty(2 * qfa_int8_page_size_bytes(kv_heads, block_size, dim), dtype=torch.int8)
    cache = qfa_int8_paged_cache_views(raw, 2, kv_heads, dim, block_size)
    v_scale = torch.ones(kv_heads, dtype=torch.float32)
    meta = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.tensor([block_size - 1, block_size]))
    q_int8 = torch.empty_like(q, dtype=torch.int8)
    q_descale = torch.empty(heads, 2, dtype=torch.float32)
    op = MagicMock(return_value=(q_int8, q_descale))
    impl._fused_quant_cache = True
    with (
        patch(f"{module}.qfa_quant_cache", op),
        patch(f"{module}.notify_kv_cache_written") as notify,
    ):
        quantized, descale = impl._prepare_qfa_inputs(q, k, v, cache, meta, None, v_scale)
        assert quantized is q_int8
        assert descale is q_descale
        op.assert_called_once()
        for original, passed in zip((q, k, v), op.call_args.args[:3]):
            assert passed.data_ptr() == original.data_ptr()
            assert passed.stride() == original.stride()
        scale, pages, offsets, k_cache, k_descale, v_cache = op.call_args.args[3:]
        assert scale is v_scale
        assert k_cache is cache[0]
        assert k_descale is cache[1]
        assert v_cache is cache[2]
        assert torch.equal(pages, torch.tensor([0, 1]))
        assert torch.equal(offsets, torch.tensor([block_size - 1, 0]))
        notify.assert_called_once_with()


def test_qfa_fusion_failure_does_not_notify_or_retry():
    impl = _impl_with(_config())
    impl._fused_quant_cache = True
    impl.kv_sharing_target_layer_name = None
    impl.reshape_and_cache = MagicMock()
    q = torch.empty(1, 1, 32, dtype=torch.bfloat16)
    cache = torch.empty(1, 1, 1, 16, 32, dtype=torch.int8)
    meta = SimpleNamespace(num_actual_tokens=1, slot_mapping=torch.tensor([0]))

    op = MagicMock(side_effect=RuntimeError("kernel failed"))
    with (
        patch("vllm_ascend.attention.attention_int8_gqa.qfa_quant_cache", op),
        patch("vllm_ascend.attention.attention_int8_gqa.notify_kv_cache_written") as notify,
        pytest.raises(RuntimeError, match="kernel failed"),
    ):
        impl._prepare_qfa_inputs(q, q, q, (cache, None, cache), meta, None, torch.ones(1))
    op.assert_called_once()
    notify.assert_not_called()
    impl.reshape_and_cache.assert_not_called()
    assert impl._fused_quant_cache
