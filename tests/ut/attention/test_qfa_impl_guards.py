# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Startup guard coverage for the QFA INT8 backend (review findings)."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.attention_int8_gqa import (
    AscendQFA3Int8Impl,
    qfa_int8_cache_spec,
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


def _config(pcp=1, skip_layers=(), *, tp=1, dcp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, tensor_parallel_size=tp, decode_context_parallel_size=dcp
        ),
        cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=list(skip_layers)),
    )


def test_supported_config_passes():
    with patch(PROFILE_PATCH, return_value=_profile(True)):
        _impl_with(_config())._validate_supported_config()


@pytest.mark.parametrize("dcp,dim,error", [(2, 256, "DCP"), (1, 512, "head dimensions")])
def test_pcp_rejects_unsupported_geometry(dcp, dim, error):
    impl = _impl_with(_config(pcp=2, dcp=dcp))
    impl.num_heads, impl.num_kv_heads, impl.head_size = 16, 1, dim
    with patch(PROFILE_PATCH, return_value=_profile(True)), pytest.raises(NotImplementedError, match=error):
        impl._validate_supported_config()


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


@pytest.mark.parametrize(
    "pcp,tp,q_heads,kv_heads,dim,actual,decode,sharded",
    [
        (4, 1, 32, 2, 256, 3, 0, False),
        (4, 2, 16, 1, 256, 3, 1, False),
        (2, 4, 8, 1, 256, 3, 1, True),
        (2, 8, 4, 1, 256, 3, 3, False),
        (8, 2, 12, 4, 128, 0, 0, False),
    ],
)
def test_pcp_cache_rows_preserve_local_query_metadata(pcp, tp, q_heads, kv_heads, dim, actual, decode, sharded):
    impl = _impl_with(_config(pcp=pcp, tp=tp))
    impl.num_heads, impl.num_kv_heads, impl.head_size = q_heads, kv_heads, dim
    impl.is_pcp_decode_sharded = sharded
    with patch(PROFILE_PATCH, return_value=_profile(True)):
        impl._validate_supported_config()

    rows = 3
    prefix = 0 if sharded else decode
    key, value = torch.randn(rows, 2 * kv_heads, dim).chunk(2, dim=1)
    slots = torch.arange(pcp * rows)
    slots[actual:rows] = -1
    meta = SimpleNamespace(
        pcp_local_num_input_tokens=rows, num_actual_tokens=actual, num_decode_tokens=decode, slot_mapping=slots
    )
    group = MagicMock(world_size=pcp)
    group.all_gather.side_effect = lambda x, dim: x.repeat(pcp)
    # Use the real allocation and slicing logic, substituting only the device launches.
    module = "vllm_ascend.attention.attention_int8_gqa"
    with (
        patch(f"{module}.get_pcp_group", return_value=group),
        patch("vllm_ascend.ops.triton.qfa_pcp._quantize_pcp_kv_kernel") as quant,
        patch(f"{module}.scatter_pcp_kv") as scatter,
        patch(f"{module}.notify_kv_cache_written") as notify,
    ):
        wrote = impl._write_pcp_cache(key, value, (), meta, torch.ones(kv_heads))

    assert meta.num_actual_tokens == actual and meta.slot_mapping is slots
    assert wrote == (prefix < rows)
    assert group.all_gather.call_count == notify.call_count == int(wrote)
    if not wrote:
        quant.__getitem__.assert_not_called()
        scatter.assert_not_called()
        return
    send = group.all_gather.call_args.args[0]
    received, local, mapping, _, n, replicated = scatter.call_args.args
    packet = quant.__getitem__.return_value.call_args.args[3]
    assert send.dtype == received.dtype == torch.int8
    assert send.data_ptr() == packet.data_ptr()
    assert send.numel() == (rows - prefix) * kv_heads * (2 * dim + 4)
    assert local.numel() == prefix * kv_heads * (2 * dim + 4)
    assert received.numel() == pcp * send.numel()
    assert mapping is slots and (n, replicated) == (rows, prefix)


@pytest.mark.parametrize("pcp,rows,slots", [(4, None, 8), (2, 2, 8), (4, 3, 12)])
def test_pcp_rejects_incomplete_cache_inputs(pcp, rows, slots):
    meta = SimpleNamespace(
        pcp_local_num_input_tokens=rows, num_actual_tokens=2, num_decode_tokens=0, slot_mapping=torch.arange(slots)
    )
    with pytest.raises(ValueError, match="PCP"):
        _impl_with(_config(pcp=pcp))._write_pcp_cache(torch.zeros(2, 2), torch.ones(2, 2), (), meta, torch.ones(1))
