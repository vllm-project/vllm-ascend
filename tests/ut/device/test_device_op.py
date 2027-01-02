import math
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch_npu

from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig
from vllm_ascend.device import device_op as dop
from vllm_ascend.device.device_op import A5DeviceAdaptor, Ascend310PDeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize("adapter", [BaseDeviceAdaptor, Ascend310PDeviceAdaptor])
def test_megamhc_custom_op_availability(registered, adapter, monkeypatch):
    monkeypatch.setattr(BaseDeviceAdaptor, "_hc_post_pre_norm", None)
    enabled = registered and adapter is BaseDeviceAdaptor
    ops = SimpleNamespace()
    x = torch.empty(1, 5120, dtype=torch.bfloat16)
    residual = x[:, None].expand(-1, 4, -1)
    op = mock.Mock(return_value=(x, None, residual, None, None, None))
    if registered:
        ops.npu_hc_post_pre_norm = op
    hc_post = mock.Mock(return_value=residual)
    with (
        mock.patch.object(torch.ops, "_C_ascend", ops),
        mock.patch("vllm_ascend.utils.enable_custom_op", return_value=True) as enable,
    ):
        args = (
            x,
            residual,
            SimpleNamespace(post=None, comb=None, pre=None),
            None,
            None,
            None,
            SimpleNamespace(weight=x[0], variance_epsilon=1e-6),
            1e-6,
            1e-6,
            3,
        )
        outputs, fp32, packed_qkv = adapter.megamhc(*args, hc_post=hc_post)
        # A missing registration must not prevent a later call from finding the op.
        ops.npu_hc_post_pre_norm = op
        adapter.megamhc(*args, hc_post=hc_post)
        if adapter is Ascend310PDeviceAdaptor:
            enable.assert_not_called()
        else:
            assert enable.call_count == (1 if registered else 2)
    updated, hidden, _, _, _ = outputs
    assert updated is residual
    assert fp32 is None and packed_qkv is None
    assert (hidden is x) == enabled
    expected_calls = (1 + int(registered)) if adapter is BaseDeviceAdaptor else 0
    assert op.call_count == expected_calls
    assert hc_post.call_count == 2 - expected_calls


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("shape", [(2, 8), (2, 3, 8), (2, 1, 3, 8)])
@pytest.mark.parametrize("inverse", [False, True])
def test_partial_rotary_preserves_storage_and_adapts_native_signature(device, shape, inverse):
    x = torch.randn(shape)
    cos, sin = torch.randn(2, 1, 1, 4), torch.randn(2, 1, 1, 4)
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile", return_value=get_hardware_profile(device)
        ),
        mock.patch.object(torch.ops._C_ascend, "inplace_partial_rotary_mul", create=True) as op,
    ):
        result = BaseDeviceAdaptor.apply_partial_rotary_inplace(x, cos, sin, start=4, end=8, inverse=inverse)
    assert result is x
    work, actual_cos, actual_sin = op.call_args.args
    assert work.ndim == 4
    assert work.data_ptr() == x.data_ptr()
    assert actual_cos is cos
    assert op.call_args.kwargs["partial_slice"] == [4, 8]
    if device == AscendDeviceType.A5:
        assert "negate_sin" not in op.call_args.kwargs
        torch.testing.assert_close(actual_sin, -sin if inverse else sin)
    else:
        assert actual_sin is sin
        assert op.call_args.kwargs["negate_sin"] is inverse


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("custom_ops", [False, True])
def test_rms_norm_cast_only_uses_supported_fused_operator(device, custom_ops):
    x, weight = torch.randn(2, 8), torch.ones(8)
    outputs = (x, x.float())
    with (
        mock.patch(
            "vllm_ascend.device.device_op.get_current_hardware_profile", return_value=get_hardware_profile(device)
        ),
        mock.patch("vllm_ascend.utils.enable_custom_op", return_value=custom_ops),
        mock.patch.object(torch.ops._C_ascend, "npu_rms_norm_cast", create=True, return_value=outputs) as op,
    ):
        result = BaseDeviceAdaptor.rms_norm_cast(x, weight, 1e-6)
    if device in (AscendDeviceType.A2, AscendDeviceType.A3) and custom_ops:
        assert result is outputs
        op.assert_called_once_with(x, weight, 1e-6)
    else:
        assert result is None
        op.assert_not_called()


@pytest.mark.parametrize(
    ("dtype_kind", "policy", "expected_scale_alg"),
    [
        ("torch_npu_fp4", DynamicMXQuantScaleAlg.CEIL, int(DynamicMXQuantScaleAlg.FP4_CEIL)),
        ("torch_fp4", DynamicMXQuantScaleAlg.CEIL, int(DynamicMXQuantScaleAlg.FP4_CEIL)),
        ("fp8", DynamicMXQuantScaleAlg.CEIL, int(DynamicMXQuantScaleAlg.CEIL)),
        ("torch_npu_fp4", DynamicMXQuantScaleAlg.MAX_EXPONENT, int(DynamicMXQuantScaleAlg.MAX_EXPONENT)),
        ("fp8", DynamicMXQuantScaleAlg.MAX_EXPONENT, int(DynamicMXQuantScaleAlg.MAX_EXPONENT)),
    ],
)
def test_a5_mx_input_quantization_selects_scale_algorithm(dtype_kind, policy, expected_scale_alg):
    dtype = {
        "torch_npu_fp4": torch_npu.float4_e2m1fn_x2,
        "torch_fp4": torch.float4_e2m1fn_x2,
        "fp8": torch.float8_e4m3fn,
    }[dtype_kind]
    x = torch.ones(4, 128, dtype=torch.bfloat16)
    quantized = torch.empty(4, 128 if dtype_kind == "fp8" else 64, dtype=torch.uint8)
    raw_scale = torch.empty(4, 4, dtype=torch.uint8)
    with (
        mock.patch(
            "vllm_ascend.quantization.utils.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        mock.patch("vllm.forward_context.is_forward_context_available", return_value=True),
        mock.patch(
            "vllm.forward_context.get_forward_context",
            return_value=SimpleNamespace(additional_kwargs={"dynamic_mx_quant_scale_alg": policy}),
        ),
        mock.patch(
            "vllm_ascend.device.device_op.torch_npu.npu_dynamic_mx_quant", return_value=(quantized, raw_scale)
        ) as quant,
    ):
        actual, actual_scale = A5DeviceAdaptor.npu_dynamic_quant(x, act_quant_type=dtype, use_mxfp_quant=True)
    quant.assert_called_once_with(x, dst_type=dtype, scale_alg=expected_scale_alg)
    assert actual is quantized
    assert actual_scale.shape == (4, 2, 2)


def test_a5_mx_input_quantization_reuses_existing_scale():
    x = torch.empty(4, 64, dtype=torch.uint8)
    scale_2d = torch.empty(4, 4, dtype=torch.uint8)
    scale_3d = torch.empty(4, 2, 2, dtype=torch.uint8)
    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_dynamic_mx_quant") as quant:
        out_x_2d, out_scale_2d = A5DeviceAdaptor.npu_dynamic_quant(
            x, scale_2d, act_quant_type=torch_npu.float4_e2m1fn_x2, use_mxfp_quant=True
        )
        out_x_3d, out_scale_3d = A5DeviceAdaptor.npu_dynamic_quant(
            x, scale_3d, act_quant_type=torch_npu.float4_e2m1fn_x2, use_mxfp_quant=True
        )
    quant.assert_not_called()
    assert out_x_2d is x
    assert out_scale_2d.shape == (4, 2, 2)
    assert out_x_3d is x
    assert out_scale_3d is scale_3d


def test_deepseek_v41_backend_is_device_routed():
    assert BaseDeviceAdaptor.get_dsv41_packed_cache_ops() is None
    with mock.patch.dict("sys.modules", {"vllm_ascend.vllm_ascend_C": mock.Mock()}):
        assert A5DeviceAdaptor.get_dsv41_packed_cache_ops().__name__ == "MixedQuantPackedCacheOps"


def test_reshape_and_cache_makes_scatter_inputs_contiguous():
    key = torch.randn(2, 3, 4).transpose(0, 1)
    value = torch.randn(2, 3, 4).transpose(0, 1)
    slot_mapping = torch.arange(8, dtype=torch.int32)[::2]
    key_cache = object()
    value_cache = object()

    assert not key.is_contiguous()
    assert not value.is_contiguous()
    assert not slot_mapping.is_contiguous()

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_scatter:
        BaseDeviceAdaptor.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping)

    mock_scatter.assert_called_once()
    call_kwargs = mock_scatter.call_args.kwargs
    assert call_kwargs["key"] is not key
    assert call_kwargs["value"] is not value
    assert call_kwargs["slot_mapping"] is not slot_mapping
    assert call_kwargs["key"].is_contiguous()
    assert call_kwargs["value"].is_contiguous()
    assert call_kwargs["slot_mapping"].is_contiguous()
    torch.testing.assert_close(call_kwargs["key"], key)
    torch.testing.assert_close(call_kwargs["value"], value)
    torch.testing.assert_close(call_kwargs["slot_mapping"], slot_mapping)
    assert call_kwargs["key_cache"] is key_cache
    assert call_kwargs["value_cache"] is value_cache
    assert call_kwargs["cache_mode"] == "Norm"


def test_base_reshape_and_cache_uses_custom_scatter_for_bnsd():
    key = torch.randn(2, 8, 64)
    value = torch.randn_like(key)
    key_cache = torch.empty(4, 8, 128, 64)
    value_cache = torch.empty_like(key_cache)
    slot_mapping = torch.arange(2, dtype=torch.int32)

    with (
        mock.patch.object(
            torch.ops._C_ascend,
            "npu_scatter_pa_kv_cache",
            create=True,
        ) as mock_custom_scatter,
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_public_scatter,
    ):
        BaseDeviceAdaptor.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            use_bnsd=True,
        )

    mock_public_scatter.assert_not_called()
    mock_custom_scatter.assert_called_once()
    assert mock_custom_scatter.call_args.args[2] is key_cache
    assert mock_custom_scatter.call_args.args[3] is value_cache
    assert mock_custom_scatter.call_args.kwargs["cache_mode"] == "Norm"
    assert mock_custom_scatter.call_args.kwargs["scatter_mode"] == "NHSD"


def test_a5_reshape_and_cache_uses_bsnd_view_for_bnsd():
    key = torch.randn(2, 8, 64)
    value = torch.randn_like(key)
    key_cache = torch.empty(4, 8, 128, 64)
    value_cache = torch.empty_like(key_cache)
    slot_mapping = torch.arange(2, dtype=torch.int32)

    with (
        mock.patch.object(
            torch.ops._C_ascend,
            "npu_scatter_pa_kv_cache",
            create=True,
        ) as mock_custom_scatter,
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_scatter_pa_kv_cache") as mock_public_scatter,
    ):
        A5DeviceAdaptor.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            use_bnsd=True,
        )

    mock_custom_scatter.assert_not_called()
    mock_public_scatter.assert_called_once()
    call_kwargs = mock_public_scatter.call_args.kwargs
    assert call_kwargs["key_cache"].shape == (4, 128, 8, 64)
    assert call_kwargs["value_cache"].shape == (4, 128, 8, 64)
    assert not call_kwargs["key_cache"].is_contiguous()
    assert not call_kwargs["value_cache"].is_contiguous()
    assert call_kwargs["key_cache"].data_ptr() == key_cache.data_ptr()
    assert call_kwargs["value_cache"].data_ptr() == value_cache.data_ptr()


def test_kv_cache_load_makes_seq_lens_contiguous():
    cache_kv_c = object()
    cache_k_pe = object()
    block_table = object()
    context_seq_len_npu = torch.arange(8, dtype=torch.int32)[::2]
    seq_starts = object()
    key = object()
    value = object()

    assert not context_seq_len_npu.is_contiguous()

    with (
        mock.patch("vllm_ascend.device.device_op.try_load_strided_mla_cache", return_value=False),
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_gather_pa_kv_cache") as mock_gather,
    ):
        BaseDeviceAdaptor.kv_cache_load(
            cache_kv_c,
            cache_k_pe,
            block_table,
            context_seq_len_npu,
            seq_starts,
            key,
            value,
        )

    mock_gather.assert_called_once()
    call_args = mock_gather.call_args.args
    assert call_args[0] is cache_kv_c
    assert call_args[1] is cache_k_pe
    assert call_args[2] is block_table
    assert call_args[3] is not context_seq_len_npu
    assert call_args[3].is_contiguous()
    torch.testing.assert_close(call_args[3], context_seq_len_npu)
    assert mock_gather.call_args.kwargs["seq_offset"] is seq_starts
    assert mock_gather.call_args.kwargs["key"] is key
    assert mock_gather.call_args.kwargs["value"] is value


@pytest.mark.parametrize(
    "shape,dim,indices,value,dtype",
    [
        ((8,), 0, [1, 4, 6], True, torch.bool),
        ((4, 3), 0, [1, 3], -1, torch.int32),
        ((4, 3), 1, [0, 2], 7, torch.int64),
        ((2, 3, 4), -2, [-1, 0], -3.5, torch.float32),
        ((2, 3), 1, [], 9, torch.int64),
        ((5,), 0, [1, 1, 3], 6, torch.int64),
    ],
)
def test_a5_index_fill_matches_torch_index_fill(shape, dim, indices, value, dtype):
    source = torch.arange(math.prod(shape)).reshape(shape)
    source = (source % 2).bool() if dtype is torch.bool else source.to(dtype)
    index = torch.tensor(indices, dtype=torch.int64)
    expected = source.clone().index_fill_(dim, index, value)
    actual_input = source.clone()

    actual = A5DeviceAdaptor.index_fill(actual_input, dim, index, value)

    assert actual is actual_input
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("adaptor", "uses_fused_kernel"),
    [
        (BaseDeviceAdaptor, True),
        (A5DeviceAdaptor, False),
        (Ascend310PDeviceAdaptor, False),
    ],
)
def test_clipped_swiglu_kernel_selection_per_adaptor(adaptor, uses_fused_kernel):
    limit, alpha, beta = 7.0, 1.702, 1.0
    x = torch.randn(2, 8)

    with mock.patch("vllm_ascend.device.device_op.torch_npu.npu_clipped_swiglu") as mock_kernel:
        out = adaptor.clipped_swiglu(x, swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta)

    if uses_fused_kernel:
        mock_kernel.assert_called_once_with(x, interleaved=False, alpha=alpha, limit=limit, bias=beta)
        return

    mock_kernel.assert_not_called()
    d = x.shape[-1] // 2
    gate = torch.clamp(x[..., :d], max=limit)
    up = torch.clamp(x[..., d:], min=-limit, max=limit)
    torch.testing.assert_close(out, gate * torch.sigmoid(alpha * gate) * (up + beta))


@pytest.mark.parametrize("compress_ratio", [0, 128])
def test_a5_forward_unpacks_cache_without_indexer(compress_ratio):
    from vllm_ascend.ops.dsa import _build_kv_cache

    compressed, swa, state = (torch.empty(0) for _ in range(3))
    layer = SimpleNamespace(
        compress_ratio=compress_ratio,
        swa_cache_layer=SimpleNamespace(kv_cache=(swa,)),
        compressor=SimpleNamespace(state_cache=SimpleNamespace(kv_cache=(state,))),
        dsa_attn=SimpleNamespace(kv_cache=(compressed,)),
    )
    with mock.patch(
        "vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE",
        get_hardware_profile(AscendDeviceType.A5),
    ):
        caches = _build_kv_cache(layer, SimpleNamespace())
    expected = (compressed, swa, state) if compress_ratio == 128 else (None, swa, None)
    assert A5DeviceAdaptor.unpack_dsa_forward_kv_cache(caches, compress_ratio) == (*expected, None, None, None)


def test_a5_indexer_reconstructs_combined_cache_from_shared_components():
    from vllm_ascend.ops.dsa import _build_kv_cache
    from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

    blocks, tokens, width, stride = 2, 4, 128, 768
    backing = torch.zeros(64 + blocks * stride, dtype=torch.int8)
    raw = backing[64:]
    data, scales = create_cache_component_views(
        raw,
        [(blocks, tokens, 1, width), (blocks, tokens, 1, 1)],
        [torch.int8, torch.float32],
        stride,
    )
    state = torch.empty(0)
    layer = SimpleNamespace(
        compress_ratio=4,
        swa_cache_layer=SimpleNamespace(kv_cache=(torch.empty(0),)),
        compressor=SimpleNamespace(state_cache=SimpleNamespace(kv_cache=(torch.empty(0),))),
        dsa_attn=SimpleNamespace(kv_cache=(torch.empty(0),)),
        indexer=SimpleNamespace(
            compressor=SimpleNamespace(state_cache=SimpleNamespace(kv_cache=(state,))),
            k_cache=SimpleNamespace(kv_cache=(data, scales)),
        ),
    )
    with mock.patch(
        "vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE",
        get_hardware_profile(AscendDeviceType.A5),
    ):
        caches = _build_kv_cache(layer, SimpleNamespace())
    actual_state, actual_data, actual_scales, full = A5DeviceAdaptor.unpack_dsa_indexer_kv_cache(caches)
    assert actual_state is state and actual_data is data and actual_scales is scales
    assert full.shape == (blocks, tokens, 1, 132)
    assert full.stride(0) == stride
    assert full.data_ptr() == data.data_ptr()
    forward = A5DeviceAdaptor.unpack_dsa_forward_kv_cache(caches, 4)
    assert forward[3] is data and forward[4] is scales
    assert forward[5].shape == full.shape
    assert forward[5].stride() == full.stride()
    assert forward[5].data_ptr() == full.data_ptr()
    full[1].fill_(3)
    expected = torch.zeros_like(backing)
    expected[64 + stride : 64 + stride + tokens * 132].fill_(3)
    torch.testing.assert_close(backing, expected)


@pytest.mark.parametrize(
    "query_lengths,weights_dtype,cache_indices,topk",
    [
        pytest.param([1], torch.float16, (0, 1), 2048, id="single-decode"),
        pytest.param([1, 1], torch.float32, (1, 0), 1024, id="batched-decode-swapped-cache"),
        pytest.param([3, 2], torch.float16, (0, 1), 2048, id="variable-query-lengths"),
    ],
)
def test_a5_c8_indexer_uses_v2_quantization_contract(query_lengths, weights_dtype, cache_indices, topk):
    tokens, heads, dim = sum(query_lengths), 32, 128
    query_dtype = torch.float8_e4m3fn
    scale_dtype = torch.float32
    quant_mode = 1
    query = torch.zeros(tokens * heads, dim, dtype=query_dtype)
    query_scale = torch.ones(tokens * heads, dtype=scale_dtype)
    key = torch.zeros(4, 128, 1, dim, dtype=query_dtype)
    key_scale = torch.ones(4, 128, 1, 1, dtype=scale_dtype)
    weights = torch.ones(tokens, heads, dtype=weights_dtype)
    query_ends = torch.tensor(query_lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    key_lengths = torch.full((len(query_lengths),), 256, dtype=torch.int32)
    block_table = torch.zeros(len(query_lengths), 2, dtype=torch.int32)
    cache = (key, key_scale) if cache_indices == (0, 1) else (key_scale, key)
    metadata = torch.empty(1024, dtype=torch.int32)
    indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    metadata_op = mock.Mock(return_value=metadata)
    indexer_op = mock.Mock(return_value=(indices, torch.empty(0)))
    with (
        mock.patch.object(
            A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops", return_value=(metadata_op, indexer_op)
        ),
        mock.patch("vllm_ascend.device.device_op.torch_npu.npu_quant_lightning_indexer", create=True) as legacy_op,
    ):
        result = A5DeviceAdaptor.indexer_select_post_process(
            query,
            query_scale,
            (tokens, heads, dim),
            weights,
            cache,
            *cache_indices,
            SimpleNamespace(block_table=block_table),
            query_ends,
            key_lengths,
            True,
            False,
            True,
            topk=topk,
        )
    assert result is indices
    legacy_op.assert_not_called()
    metadata_op.assert_called_once()
    indexer_op.assert_called_once()
    metadata_kwargs = metadata_op.call_args.kwargs
    kwargs = indexer_op.call_args.kwargs
    expected_cumulative = torch.tensor([0, *query_ends.tolist()], dtype=torch.int32)
    for call_kwargs in (metadata_kwargs, kwargs):
        torch.testing.assert_close(call_kwargs["cu_seqlens_q"], expected_cumulative)
        assert call_kwargs["seqused_k"] is key_lengths
        assert call_kwargs["quant_mode"] == quant_mode
        assert call_kwargs["topk"] == topk
        assert call_kwargs["layout_q"] == "TND"
        assert call_kwargs["layout_k"] == "PA_BBND"
        assert call_kwargs["mask_mode"] == 3
        assert call_kwargs["cmp_ratio"] == 1
    assert metadata_kwargs["batch_size"] == len(query_lengths)
    assert metadata_kwargs["num_heads_q"] == heads
    assert metadata_kwargs["head_dim"] == dim
    assert kwargs["metadata"] is metadata
    assert kwargs["block_table"] is block_table
    assert kwargs["key"] is key
    assert kwargs["query"].shape == (tokens, heads, dim)
    assert kwargs["query"].data_ptr() == query.data_ptr()
    assert kwargs["query_dequant_scale"].shape == (tokens, heads)
    assert kwargs["key_dequant_scale"].shape == (4, 128, 1)
    assert kwargs["key_dequant_scale"].data_ptr() == key_scale.data_ptr()
    assert kwargs["weights"].dtype == scale_dtype
    torch.testing.assert_close(kwargs["weights"], weights.to(scale_dtype))
    assert kwargs["return_value"] == 0


@pytest.mark.parametrize(
    "query_dtype,cache_dtype",
    [
        pytest.param(torch.bfloat16, torch.float8_e4m3fn, id="invalid-query"),
        pytest.param(torch.float8_e4m3fn, torch.bfloat16, id="invalid-cache"),
    ],
)
def test_a5_c8_indexer_rejects_non_fp8_inputs_before_launch(query_dtype, cache_dtype):
    with (
        mock.patch.object(A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops") as loader,
        pytest.raises(ValueError, match="requires FP8 E4M3"),
    ):
        A5DeviceAdaptor.indexer_select_post_process(
            torch.zeros(32, 128, dtype=query_dtype),
            torch.ones(32),
            (1, 32, 128),
            torch.ones(1, 32),
            (torch.zeros(1, 128, 1, 128, dtype=cache_dtype), torch.ones(1, 128, 1, 1)),
            0,
            1,
            SimpleNamespace(),
            torch.tensor([1]),
            torch.tensor([128]),
            True,
            False,
            True,
        )
    loader.assert_not_called()


def test_a5_c8_indexer_without_scale_preserves_unquantized_fallback():
    query = torch.zeros(1, 32, 128, dtype=torch.bfloat16)
    key = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    weights = torch.ones(1, 32)
    query_ends = torch.tensor([1], dtype=torch.int32)
    key_lengths = torch.tensor([128], dtype=torch.int32)
    block_table = torch.zeros(1, 1, dtype=torch.int32)
    indices = torch.full((1, 1, 2048), -1, dtype=torch.int32)
    with (
        mock.patch.object(A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops") as loader,
        mock.patch(
            "vllm_ascend.device.device_op.torch_npu.npu_lightning_indexer",
            create=True,
            return_value=(indices, torch.empty(0)),
        ) as op,
    ):
        result = A5DeviceAdaptor.indexer_select_post_process(
            query,
            None,
            query.shape,
            weights,
            (key, None),
            0,
            1,
            SimpleNamespace(block_table=block_table),
            query_ends,
            key_lengths,
            True,
            False,
            True,
        )
    assert result is indices
    loader.assert_not_called()
    assert op.call_args.kwargs["actual_seq_lengths_query"] is query_ends
    assert op.call_args.kwargs["actual_seq_lengths_key"] is key_lengths


@pytest.mark.parametrize("topk", [1024, 2048])
def test_c8_selector_reuses_builder_metadata_across_layers(topk):
    dtype = torch.float8_e4m3fn
    config = A5DeviceAdaptor.get_indexer_metadata_config(
        SimpleNamespace(cache_sparse_li_c8=True, dtype=dtype),
        SimpleNamespace(index_n_heads=32, index_head_dim=128, index_topk=topk),
    )
    assert config == QLIMetadataConfig(32, 128, 1, topk=topk)
    metadata_op = mock.Mock(return_value=torch.arange(1024, dtype=torch.int32))
    prepared = QLIMetadataBuffers(config, 2).build(
        "target", torch.tensor([0, 1, 2]), torch.tensor([32, 64]), metadata_op
    )
    select_op = mock.Mock(return_value=(torch.empty(2, 1, topk), None))
    metadata = SimpleNamespace(block_table=torch.zeros(2, 1, dtype=torch.int32), qli_inputs=prepared)
    with mock.patch.object(
        A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops", return_value=(metadata_op, select_op)
    ):
        for _ in range(4):
            A5DeviceAdaptor.indexer_select_post_process(
                torch.zeros(64, 128, dtype=dtype),
                torch.ones(64),
                (2, 32, 128),
                torch.ones(2, 32),
                (torch.zeros(1, 128, 1, 128, dtype=dtype), torch.ones(1, 128, 1, 1)),
                0,
                1,
                metadata,
                torch.tensor([1, 2]),
                torch.tensor([32, 64]),
                True,
                False,
                True,
                topk=topk,
            )
    metadata_op.assert_called_once()
    assert metadata_op.call_args.kwargs["topk"] == topk
    assert select_op.call_count == 4
    for call in select_op.call_args_list:
        assert call.kwargs["topk"] == topk
        assert call.kwargs["metadata"] is prepared.metadata
        assert call.kwargs["cu_seqlens_q"] is prepared.query_start_loc
        assert call.kwargs["seqused_k"] is prepared.seq_lens


@pytest.mark.parametrize("topk", [1024, 2048])
@pytest.mark.parametrize("prepared_in_builder", [True, False])
@pytest.mark.parametrize(
    "query_lengths,cache_indices,weights_dtype",
    [
        pytest.param([1], (0, 1), torch.float16, id="single-decode"),
        pytest.param([1, 1], (1, 0), torch.float32, id="batched-decode-swapped-cache"),
        pytest.param([3, 2], (0, 1), torch.float16, id="variable-query-lengths"),
    ],
)
def test_c4_selector_preserves_packed_layout_and_reuses_metadata(
    prepared_in_builder, query_lengths, cache_indices, weights_dtype, topk
):
    tokens, heads, logical_dim = sum(query_lengths), 32, 128
    query = torch.zeros(tokens * heads, logical_dim // 2, dtype=torch.uint8)
    query_scale = torch.ones(tokens, heads, logical_dim // 64, 2, dtype=torch.uint8)
    key = torch.zeros(4, 128, 1, logical_dim // 2, dtype=torch.uint8)
    key_scale = torch.ones(4, 128, 1, logical_dim // 64, 2, dtype=torch.uint8)
    cache = (key, key_scale) if cache_indices == (0, 1) else (key_scale, key)
    query_ends = torch.tensor(query_lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cumulative = torch.cat((torch.zeros(1, dtype=torch.int32), query_ends))
    lengths = torch.full((len(query_lengths),), 256, dtype=torch.int32)
    config = QLIMetadataConfig(heads, logical_dim, 5, topk=topk)
    metadata_op = mock.Mock(return_value=torch.arange(1024, dtype=torch.int32))
    prepared = (
        QLIMetadataBuffers(config, 4).build("target", cumulative, lengths, metadata_op) if prepared_in_builder else None
    )
    indices = torch.full((tokens, 1, topk), -1, dtype=torch.int32)
    select_op = mock.Mock(return_value=(indices, None))
    metadata = SimpleNamespace(block_table=torch.zeros(len(query_lengths), 2, dtype=torch.int32), qli_inputs=prepared)
    weights = torch.ones(tokens, heads, dtype=weights_dtype)
    with mock.patch.object(
        A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops", return_value=(metadata_op, select_op)
    ):
        for _ in range(4):
            result = A5DeviceAdaptor.indexer_select_post_process(
                query,
                query_scale,
                (tokens, heads, logical_dim),
                weights,
                cache,
                *cache_indices,
                metadata,
                query_ends,
                lengths,
                False,
                True,
                True,
                topk=topk,
            )
            assert result is indices
    assert metadata_op.call_count == (1 if prepared_in_builder else 4)
    assert select_op.call_count == 4
    assert metadata_op.call_args.kwargs["head_dim"] == logical_dim
    assert metadata_op.call_args.kwargs["quant_mode"] == 5
    for call in metadata_op.call_args_list:
        assert call.kwargs["topk"] == topk
    for call in select_op.call_args_list:
        q, k, w, q_scale, k_scale = call.args
        assert q.shape == (tokens, heads, logical_dim // 2)
        assert q.data_ptr() == query.data_ptr()
        assert k is key and q_scale is query_scale and k_scale is key_scale
        assert w.dtype == torch.float32
        assert call.kwargs["quant_mode"] == 5
        assert call.kwargs["topk"] == topk
        torch.testing.assert_close(call.kwargs["cu_seqlens_q"], cumulative)
        torch.testing.assert_close(call.kwargs["seqused_k"], lengths)
        if prepared is not None:
            assert call.kwargs["metadata"] is prepared.metadata
            assert call.kwargs["cu_seqlens_q"] is prepared.query_start_loc


@pytest.mark.parametrize("topk", [1024, 2048])
def test_c4_selector_metadata_config_uses_logical_head_dim(topk):
    spec = SimpleNamespace(cache_sparse_li_c4=True, cache_sparse_li_c8=False, dtype=torch.uint8, head_size=64)
    config = A5DeviceAdaptor.get_indexer_metadata_config(
        spec, SimpleNamespace(index_n_heads=32, index_head_dim=128, index_topk=topk)
    )
    assert config == QLIMetadataConfig(32, 128, 5, topk=topk)


def test_a5_part1_defaults_to_fp8_writer():
    kv = torch.zeros((1, 128), dtype=torch.float8_e4m3fn)
    key_cache = torch.zeros((1, 1, 1, 128), dtype=torch.float8_e4m3fn)
    scale_cache = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    slot = torch.zeros((1,), dtype=torch.int32)
    with mock.patch.object(dop, "_write_index_key") as writer:
        out_kv, out_scale = A5DeviceAdaptor.indexer_quant_scatter_part1(
            kv, key_cache, None, slot, indexer_scale_cache=scale_cache
        )
    assert out_kv is kv
    assert out_scale is None
    writer.assert_called_once_with("fp8", kv, slot, key_cache, scale_cache)


def test_a5_part1_uses_explicit_packaged_writer_format():
    kv = torch.zeros((1, 128), dtype=torch.bfloat16)
    key_cache = torch.zeros((1, 1, 1, 64), dtype=torch.uint8)
    scale_cache = torch.zeros((1, 1, 1, 4), dtype=torch.uint8)
    slot = torch.zeros((1,), dtype=torch.int32)
    with mock.patch.object(dop, "_write_index_key") as writer:
        A5DeviceAdaptor.indexer_quant_scatter_part1(
            kv,
            key_cache,
            None,
            slot,
            indexer_scale_cache=scale_cache,
            indexer_kv_format="mxfp4",
        )
    writer.assert_called_once_with("mxfp4", kv, slot, key_cache, scale_cache)


def test_a5_part1_writes_hif4_values_and_defers_scales_to_part3():
    kv = torch.zeros((2, 128), dtype=torch.bfloat16)
    key_cache = torch.zeros((1, 2, 1, 64), dtype=torch.uint8)
    scale_cache = torch.zeros((1, 2, 1, 2), dtype=torch.float32)
    slot = torch.tensor([0, 1], dtype=torch.int32)
    values = torch.ones((2, 64), dtype=torch.uint8)
    scales = torch.ones((2, 2), dtype=torch.float32)
    with (
        mock.patch.object(dop, "_quantize_indexer_hif4", return_value=(values, scales)) as quantize,
        mock.patch.object(dop, "_scatter_paged_indexer_cache") as scatter,
        mock.patch.object(dop, "_write_index_key") as writer,
    ):
        out_kv, out_scale = A5DeviceAdaptor.indexer_quant_scatter_part1(
            kv,
            key_cache,
            None,
            slot,
            indexer_scale_cache=scale_cache,
            indexer_kv_format="hif4",
        )
    assert out_kv is values
    assert out_scale is scales
    quantize.assert_called_once_with(kv)
    scatter.assert_called_once_with(key_cache, slot, values)
    writer.assert_not_called()


def test_a5_part3_writes_hif4_scale_plane():
    scale_cache = torch.zeros((1, 2, 1, 2), dtype=torch.float32)
    slot = torch.tensor([0, 1], dtype=torch.int32)
    scales = torch.ones((2, 1, 2), dtype=torch.float32)
    with mock.patch.object(dop, "_scatter_paged_indexer_cache") as scatter:
        A5DeviceAdaptor.dsa_indexer_scatter_scale_part3(scales, scale_cache, slot)
    scatter.assert_called_once_with(scale_cache, slot, scales)
    with mock.patch.object(dop, "_scatter_paged_indexer_cache") as scatter:
        A5DeviceAdaptor.dsa_indexer_scatter_scale_part3(None, scale_cache, slot)
    scatter.assert_not_called()


def test_a5_quant_scatter_publishes_hif4_values_and_scales():
    query = torch.zeros((2, 2, 128), dtype=torch.bfloat16)
    key = torch.zeros((2, 128), dtype=torch.bfloat16)
    key_cache = torch.zeros((1, 2, 1, 64), dtype=torch.uint8)
    scale_cache = torch.zeros((1, 2, 1, 2), dtype=torch.float32)
    slot = torch.tensor([0, 1], dtype=torch.int32)
    q_quant = torch.zeros((2, 2, 64), dtype=torch.uint8)
    q_scale = torch.ones((2, 2, 2), dtype=torch.float32)
    kv_values = torch.zeros((2, 64), dtype=torch.uint8)
    kv_scale = torch.ones((2, 2), dtype=torch.float32)
    with (
        mock.patch.object(A5DeviceAdaptor, "indexer_quantize_query", return_value=(q_quant, q_scale)) as quant_query,
        mock.patch.object(A5DeviceAdaptor, "indexer_quant_scatter_part1", return_value=(kv_values, kv_scale)) as part1,
        mock.patch.object(A5DeviceAdaptor, "dsa_indexer_scatter_scale_part3") as part3,
    ):
        out_q, out_q_scale, out_kv, out_kv_scale = A5DeviceAdaptor.indexer_quant_scatter(
            query,
            key,
            key_cache,
            scale_cache,
            None,
            slot,
            indexer_kv_format="hif4",
        )
    assert out_q is q_quant
    assert out_q_scale is q_scale
    assert out_kv is kv_values
    assert out_kv_scale is kv_scale
    quant_query.assert_called_once_with(query, "hif4")
    part1.assert_called_once_with(
        key,
        key_cache,
        None,
        slot,
        indexer_scale_cache=scale_cache,
        indexer_kv_format="hif4",
    )
    part3.assert_called_once_with(kv_scale, scale_cache, slot)


_HIF4_PAGED_BLOCKS = 4
_HIF4_PAGED_BLOCK_SIZE = 8
_HIF4_HEAD_DIM = 128
_HIF4_VALUES_PER_ROW = _HIF4_HEAD_DIM // 2


def _hif4_paged_cache(dtype: torch.dtype, width: int) -> torch.Tensor:
    return torch.zeros(_HIF4_PAGED_BLOCKS, _HIF4_PAGED_BLOCK_SIZE, 1, width, dtype=dtype)


def _hif4_paged_rows(count: int) -> torch.Tensor:
    """Distinct, non-zero packed rows so a wrongly addressed write is visible."""
    rows = torch.arange(1, count + 1, dtype=torch.float32).reshape(count, 1, 1)
    return rows.expand(count, 1, _HIF4_VALUES_PER_ROW).contiguous().to(torch.uint8)


def test_hif4_scatter_lands_on_the_slot_block_and_offset():
    cache = _hif4_paged_cache(torch.uint8, _HIF4_VALUES_PER_ROW)
    slots = torch.tensor([0, _HIF4_PAGED_BLOCK_SIZE + 1, 3 * _HIF4_PAGED_BLOCK_SIZE + 7])
    rows = _hif4_paged_rows(slots.numel())

    dop._scatter_paged_indexer_cache(cache, slots, rows)

    for slot, row in zip(slots.tolist(), rows.tolist()):
        block, offset = divmod(slot, _HIF4_PAGED_BLOCK_SIZE)
        assert cache[block, offset, 0].tolist() == row[0]
    # Exactly the addressed rows moved, nothing else.
    written = (cache != 0).any(dim=-1).any(dim=-1)
    assert int(written.sum()) == slots.numel()


def test_hif4_pad_slots_do_not_wrap_into_the_last_block():
    cache = _hif4_paged_cache(torch.uint8, _HIF4_VALUES_PER_ROW)
    slots = torch.tensor([_HIF4_PAGED_BLOCK_SIZE + 2, -1, -1])
    rows = _hif4_paged_rows(slots.numel())

    dop._scatter_paged_indexer_cache(cache, slots, rows)

    # The one real token is written.
    assert cache[1, 2, 0].tolist() == rows[0, 0].tolist()
    # The padding rows must not have reached the last block's last row ...
    assert int(cache[_HIF4_PAGED_BLOCKS - 1, _HIF4_PAGED_BLOCK_SIZE - 1].sum()) == 0
    # ... nor any slot other than the one they were redirected onto.
    written = (cache != 0).any(dim=-1).any(dim=-1)
    assert int(written.sum()) == 1


def test_hif4_pad_slots_keep_the_first_row_value():
    cache = _hif4_paged_cache(torch.uint8, _HIF4_VALUES_PER_ROW)
    slots = torch.tensor([0, -1])
    rows = _hif4_paged_rows(slots.numel())

    dop._scatter_paged_indexer_cache(cache, slots, rows)

    # Row 0 is written last, so the padding rows redirecting onto it cannot
    # clobber it with the value it held before the write.
    assert cache[0, 0, 0].tolist() == rows[0, 0].tolist()


@pytest.mark.parametrize(
    "slots",
    [
        [-1, -1, -1],
        [-1, _HIF4_PAGED_BLOCK_SIZE + 2, -1],
        [-1, 2 * _HIF4_PAGED_BLOCK_SIZE + 3],
        [0, -1],
    ],
)
def test_hif4_pad_only_and_leading_pad_mappings_leave_other_slots_untouched(slots: list[int]):
    values = _hif4_paged_cache(torch.uint8, _HIF4_VALUES_PER_ROW)
    values.fill_(0x5A)
    scales_per_row = _HIF4_HEAD_DIM // 64
    scale_cache = _hif4_paged_cache(torch.float32, scales_per_row)
    scale_cache.fill_(0.25)
    rows = _hif4_paged_rows(len(slots))
    scales = torch.arange(1, len(slots) * scales_per_row + 1, dtype=torch.float32).reshape(
        len(slots), 1, scales_per_row
    )
    expected_values = values.clone()
    expected_scales = scale_cache.clone()
    for row_idx, slot in enumerate(slots):
        if slot >= 0:
            block, offset = divmod(slot, _HIF4_PAGED_BLOCK_SIZE)
            expected_values[block, offset] = rows[row_idx]
            expected_scales[block, offset] = scales[row_idx]
    slot_mapping = torch.tensor(slots)

    dop._scatter_paged_indexer_cache(values, slot_mapping, rows)
    dop._scatter_paged_indexer_cache(scale_cache, slot_mapping, scales)

    # A graph-replay or idle-DP batch can have no compressed output (all PAD)
    # or leading padding. Padding rows must not modify slot 0 (the reserved
    # null page) or any other slot not selected by a valid row.
    assert torch.equal(values, expected_values)
    assert torch.equal(scale_cache, expected_scales)


def test_hif4_empty_slot_mapping_is_a_no_op():
    values = _hif4_paged_cache(torch.uint8, _HIF4_VALUES_PER_ROW)
    values.fill_(0x5A)
    scales_per_row = _HIF4_HEAD_DIM // 64
    scale_cache = _hif4_paged_cache(torch.float32, scales_per_row)
    scale_cache.fill_(0.25)
    expected_values = values.clone()
    expected_scales = scale_cache.clone()
    slot_mapping = torch.empty(0, dtype=torch.int64)

    dop._scatter_paged_indexer_cache(values, slot_mapping, torch.empty((0, 1, _HIF4_VALUES_PER_ROW), dtype=torch.uint8))
    dop._scatter_paged_indexer_cache(
        scale_cache, slot_mapping, torch.empty((0, 1, scales_per_row), dtype=torch.float32)
    )

    assert torch.equal(values, expected_values)
    assert torch.equal(scale_cache, expected_scales)


def test_hif4_scatter_writes_the_scale_plane():
    scales_per_row = _HIF4_HEAD_DIM // 64
    values = _hif4_paged_cache(torch.uint8, _HIF4_VALUES_PER_ROW)
    scale_cache = _hif4_paged_cache(torch.float32, scales_per_row)
    slots = torch.tensor([_HIF4_PAGED_BLOCK_SIZE + 3, -1])
    rows = _hif4_paged_rows(slots.numel())
    scales = torch.full((slots.numel(), 1, scales_per_row), 0.5, dtype=torch.float32)

    dop._scatter_paged_indexer_cache(values, slots, rows)
    dop._scatter_paged_indexer_cache(scale_cache, slots, scales)

    assert torch.equal(scale_cache[1, 3, 0], scales[0, 0])
    assert int(scale_cache[_HIF4_PAGED_BLOCKS - 1, _HIF4_PAGED_BLOCK_SIZE - 1].sum()) == 0


def test_hif4_quantize_packs_values_and_block_scales(monkeypatch):
    calls: list[tuple[tuple[int, ...], int]] = []

    def fake_quant(x: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((tuple(x.shape), axis))
        return (
            torch.zeros(x.shape[0], _HIF4_VALUES_PER_ROW, dtype=torch.uint8),
            torch.zeros(x.shape[0], _HIF4_HEAD_DIM // 64, dtype=torch.float32),
        )

    monkeypatch.setattr(dop, "hif4_dynamic_quant", fake_quant)

    values, scales = dop._quantize_indexer_hif4(torch.randn(2, 3, _HIF4_HEAD_DIM))

    assert calls == [((6, _HIF4_HEAD_DIM), -1)]
    assert (values.dtype, values.shape) == (torch.uint8, (2, 3, _HIF4_VALUES_PER_ROW))
    assert (scales.dtype, scales.shape) == (torch.float32, (2, 3, 2))


def test_hif4_quantize_rejects_a_head_dim_off_the_block(monkeypatch):
    quant = mock.Mock()
    monkeypatch.setattr(dop, "hif4_dynamic_quant", quant)

    with pytest.raises(ValueError, match="is not a multiple of the HiFloat4 block"):
        dop._quantize_indexer_hif4(torch.randn(1, 64 + 32))

    quant.assert_not_called()


def test_a5_warmup_writes_fp8_dummy_cache():
    hidden = torch.zeros((2, 128), dtype=torch.bfloat16)
    slot = torch.zeros((2,), dtype=torch.int32)
    with mock.patch.object(dop, "_write_index_key") as writer:
        A5DeviceAdaptor.warmup_indexer_quant_scatter(hidden, slot)
    quant_mode, key, written_slot, data_cache, scale_cache = writer.call_args.args
    assert quant_mode == "fp8"
    assert key is hidden
    torch.testing.assert_close(written_slot, torch.full_like(slot, -1))
    assert data_cache.shape == (1, 1, 1, 128)
    assert data_cache.dtype == torch.float8_e4m3fn
    assert scale_cache.shape == (1, 1, 1, 1)
    assert scale_cache.dtype == torch.float32


def test_a5_warmup_uses_hif4_quantizer():
    hidden = torch.zeros((2, 128), dtype=torch.bfloat16)
    slot = torch.zeros((2,), dtype=torch.int32)
    with (
        mock.patch.object(dop, "_quantize_indexer_hif4") as quantize,
        mock.patch.object(dop, "_write_index_key") as writer,
    ):
        A5DeviceAdaptor.warmup_indexer_quant_scatter(hidden, slot, indexer_kv_format="hif4")
    quantize.assert_called_once_with(hidden)
    writer.assert_not_called()


def test_write_index_key_routes_both_formats_to_the_packaged_writer():
    raw = mock.Mock()
    ops_mod: Any = ModuleType("cann_ops_transformer.ops")
    ops_mod.indexer_quant_cache = raw
    top_mod: Any = ModuleType("cann_ops_transformer")
    top_mod.ops = ops_mod
    key = torch.zeros((2, 128), dtype=torch.bfloat16)
    slot = torch.tensor([3, -1], dtype=torch.int32)
    fp8_data = torch.zeros((1, 1, 1, 128), dtype=torch.float8_e4m3fn)
    fp8_scale = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
    mx_data = torch.zeros((1, 1, 1, 64), dtype=torch.uint8)
    mx_scale = torch.zeros((1, 1, 1, 4), dtype=torch.uint8)

    with mock.patch.dict(sys.modules, {"cann_ops_transformer": top_mod, "cann_ops_transformer.ops": ops_mod}):
        dop._write_index_key("fp8", key, slot, fp8_data, fp8_scale)
        dop._write_index_key("mxfp4", key, slot, mx_data, mx_scale)

    fp8_call, mx_call = raw.call_args_list
    assert fp8_call.args[0] is fp8_data
    assert fp8_call.args[1] is fp8_scale
    assert fp8_call.args[2].data_ptr() == key.data_ptr()
    assert fp8_call.args[3].dtype == torch.int32
    assert fp8_call.kwargs == {"quant_mode": "fp8", "round_scale": False}
    assert mx_call.args[0] is mx_data
    assert mx_call.args[1] is mx_scale
    assert mx_call.kwargs == {"quant_mode": "mxfp4"}


def test_pack_mxfp4_scale_accepts_flat_and_paired_bytes():
    flat = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
    packed = dop._pack_mxfp4_scale(flat)
    assert packed.dtype == torch.float8_e8m0fnu
    assert packed.shape == (2, 2, 2)
    torch.testing.assert_close(packed.view(torch.uint8), flat.reshape(2, 2, 2), rtol=0, atol=0)

    paired = flat.reshape(2, 2, 2)
    torch.testing.assert_close(dop._pack_mxfp4_scale(paired).view(torch.uint8), paired, rtol=0, atol=0)


def test_a5_prepare_dsa_indexer_key_scale_uses_format():
    key_scale = torch.arange(8, dtype=torch.uint8).reshape(1, 2, 1, 4)
    prepared_key_scale = A5DeviceAdaptor.prepare_dsa_indexer_key_scale(key_scale, indexer_kv_format="mxfp4")
    assert prepared_key_scale.shape == (1, 2, 1, 2, 2)
    assert prepared_key_scale.dtype == torch.float8_e8m0fnu
    fp8_key_scale = torch.ones((1, 2, 1, 1), dtype=torch.float32)
    prepared_fp8 = A5DeviceAdaptor.prepare_dsa_indexer_key_scale(fp8_key_scale, indexer_kv_format="fp8")
    assert prepared_fp8.shape == (1, 2, 1)
    assert prepared_fp8.dtype == torch.float32
    hif4_key_scale = torch.arange(4, dtype=torch.float32).reshape(1, 2, 1, 2)
    prepared_hif4 = A5DeviceAdaptor.prepare_dsa_indexer_key_scale(hif4_key_scale, indexer_kv_format="hif4")
    assert prepared_hif4.shape == (1, 2, 1, 2)
    assert prepared_hif4.dtype == torch.float32
    assert prepared_hif4 is hif4_key_scale


def test_a5_indexer_quantize_query_routes_by_format():
    fp8_query = torch.zeros((1, 2, 4), dtype=torch.float8_e4m3fn)
    fp8_scale = torch.ones((1, 2), dtype=torch.float32)
    mx_query = torch.arange(8, dtype=torch.uint8).reshape(1, 2, 4)
    mx_scale = torch.arange(8, dtype=torch.uint8).reshape(1, 2, 2, 2)
    hif4_query = torch.arange(8, dtype=torch.uint8).reshape(1, 2, 4)
    hif4_scale = torch.ones((1, 2, 2), dtype=torch.float32)
    with (
        mock.patch.object(torch_npu, "npu_dynamic_quant", return_value=(fp8_query, fp8_scale)) as fp8_op,
        mock.patch.object(torch_npu, "npu_dynamic_mx_quant", return_value=(mx_query, mx_scale), create=True) as mx_op,
        mock.patch.object(dop, "_quantize_indexer_hif4", return_value=(hif4_query, hif4_scale)) as hif4_op,
    ):
        q, s = A5DeviceAdaptor.indexer_quantize_query("q", indexer_kv_format="fp8")
        assert q is fp8_query
        assert s.dtype == torch.float32
        fp8_op.assert_called_once_with("q", dst_type=torch.float8_e4m3fn)
        q, s = A5DeviceAdaptor.indexer_quantize_query("q", indexer_kv_format="mxfp4")
        assert q.shape == (1, 2, 4)
        assert q.dtype == torch.float4_e2m1fn_x2
        assert s.shape == (1, 2, 2, 2)
        assert s.dtype == torch.float8_e8m0fnu
        mx_op.assert_called_once_with("q", dst_type=torch_npu.float4_e2m1fn_x2)
        q, s = A5DeviceAdaptor.indexer_quantize_query("q", indexer_kv_format="hif4")
        assert q is hif4_query
        assert s is hif4_scale
        hif4_op.assert_called_once_with("q")


def test_get_dsa_indexer_quant_mode_follows_format():
    assert BaseDeviceAdaptor.get_dsa_indexer_quant_mode("int8") == 2
    assert A5DeviceAdaptor.get_dsa_indexer_quant_mode("fp8") == 1
    assert A5DeviceAdaptor.get_dsa_indexer_quant_mode("mxfp4") == 5
    assert A5DeviceAdaptor.get_dsa_indexer_quant_mode("hif4") == 6


def test_get_dsa_indexer_kv_dtype_follows_format():
    assert BaseDeviceAdaptor.get_dsa_indexer_kv_dtype("int8") == torch.int8
    assert A5DeviceAdaptor.get_dsa_indexer_kv_dtype("fp8") == torch.float8_e4m3fn
    assert A5DeviceAdaptor.get_dsa_indexer_kv_dtype("mxfp4") == torch.uint8
    assert A5DeviceAdaptor.get_dsa_indexer_kv_dtype("hif4") == torch.uint8


def test_dsa_lightning_indexer_metadata_buffer_size_follows_device_cores():
    assert BaseDeviceAdaptor.get_dsa_lightning_indexer_metadata_buffer_size(torch.device("cpu")) == 1024
    with mock.patch.object(
        torch.npu,
        "get_device_properties",
        return_value=SimpleNamespace(cube_core_num=32, vector_core_num=64),
    ):
        assert A5DeviceAdaptor.get_dsa_lightning_indexer_metadata_buffer_size(torch.device("cpu")) == 1024
    with mock.patch.object(
        torch.npu,
        "get_device_properties",
        return_value=SimpleNamespace(cube_core_num=48, vector_core_num=96),
    ):
        assert A5DeviceAdaptor.get_dsa_lightning_indexer_metadata_buffer_size(torch.device("cpu")) == 2048
