import math
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch
import torch_npu

from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig
from vllm_ascend.device import device_op
from vllm_ascend.device.device_op import A5DeviceAdaptor, Ascend310PDeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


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


@pytest.mark.parametrize("adaptor", [BaseDeviceAdaptor, A5DeviceAdaptor])
@pytest.mark.parametrize("block_table_mode", ["pa", "none", "omitted"])
@pytest.mark.parametrize("contiguous", [False, True])
def test_fia_only_contiguizes_non_pa_inputs(adaptor, block_table_mode, contiguous):
    use_pa = block_table_mode == "pa"
    omit_block_table = block_table_mode == "omitted"
    key = torch.randn(2, 3, 4).transpose(0, 1)
    value = torch.randn_like(key)
    if contiguous:
        key = key.contiguous()
        value = value.contiguous()
    block_table = torch.tensor([[0]], dtype=torch.int32) if use_pa else None
    kwargs = {} if omit_block_table else {"block_table": block_table}
    expected = (object(), object())

    with mock.patch(
        "vllm_ascend.device.device_op.torch_npu.npu_fused_infer_attention_score", return_value=expected
    ) as mock_fia:
        result = adaptor.npu_fused_infer_attention_score(
            query=torch.randn(3, 2, 4),
            key=key,
            value=value,
            attn_metadata=None,
            key_cache=None,
            value_cache=None,
            current_key=key,
            current_value=value,
            num_heads=2,
            num_key_value_heads=2,
            head_size=4,
            scale=0.5,
            is_prefill_no_cache=not use_pa,
            **kwargs,
        )

    assert result is expected
    mock_fia.assert_called_once()
    call_kwargs = mock_fia.call_args.kwargs
    for name, original in (("key", key), ("value", value)):
        actual = call_kwargs[name]
        torch.testing.assert_close(actual, original)
        if use_pa or contiguous:
            assert actual is original
        else:
            assert actual.is_contiguous()
            assert actual.data_ptr() != original.data_ptr()
        if use_pa:
            assert actual.stride() == original.stride()
    assert call_kwargs.get("block_table") is block_table
    assert ("block_table" in call_kwargs) is (not omit_block_table)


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


def _profile_with_capabilities(*caps: HardwareCapability):
    base = get_hardware_profile(AscendDeviceType.A5)
    return replace(base, capabilities=base.capabilities | frozenset(caps))


def test_delivered_mhc_pre_and_post_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    residual = torch.randn(3, 4, 8)
    fn, scale, base = torch.randn(24, 32), torch.randn(3), torch.randn(24)

    delivered_pre = mock.MagicMock(
        return_value=(torch.zeros(3, 8), torch.ones(3, 4), torch.zeros(3, 16), None, None, None, None, None)
    )
    delivered_post = mock.MagicMock(return_value=residual)
    custom_pre = mock.MagicMock(return_value=(torch.zeros(3, 8), torch.ones(3, 4), torch.zeros(3, 4, 4)))
    custom_post = mock.MagicMock(return_value=residual.unsqueeze(0))

    monkeypatch.setattr(
        BaseDeviceAdaptor,
        "_load_cann_transformer_op",
        staticmethod(lambda name, **_kw: delivered_pre if name == "mhc_pre_sinkhorn" else delivered_post),
    )
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v2", custom_pre, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", custom_post, raising=False)

    mhc_profile = _profile_with_capabilities(HardwareCapability.MHC_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: mhc_profile)
    hin, h_post, comb = BaseDeviceAdaptor.mhc_pre(residual, fn, scale, base, 4, 20, 1e-5, 1e-6)
    assert delivered_pre.call_args.args[4:] == (4, 20, 1e-6, 1e-5, False, None)
    assert (hin.shape, h_post.shape, comb.shape) == ((3, 8), (3, 4), (3, 4, 4))
    assert BaseDeviceAdaptor.mhc_post(hin, residual, h_post, comb) is residual
    delivered_post.assert_called_once_with(residual, comb, hin, h_post)

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    BaseDeviceAdaptor.mhc_pre(residual, fn, scale, base, 4, 20, 1e-5, 1e-6)
    BaseDeviceAdaptor.mhc_post(hin, residual, h_post, comb)
    custom_pre.assert_called_once()
    custom_post.assert_called_once()


@pytest.mark.parametrize(
    ("slots", "expected"),
    [
        ([5, 130], [-1, 130]),
        ([[0, 7], [1, 3]], [[-1, -1], [1, 3]]),
    ],
)
def test_delivered_dsa_compressor_null_block_masking(monkeypatch: pytest.MonkeyPatch, slots, expected) -> None:
    out = torch.ones(2, 8)
    monkeypatch.setattr(
        BaseDeviceAdaptor,
        "_load_cann_transformer_op",
        staticmethod(lambda *_a, **_kw: mock.MagicMock(return_value=out)),
    )
    monkeypatch.setattr(torch_npu, "npu_rms_norm", lambda x, w, eps: (x, None), raising=False)
    comp_profile = _profile_with_capabilities(HardwareCapability.COMPRESSOR_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: comp_profile)

    _, masked = BaseDeviceAdaptor.dsa_compressor(
        out,
        out,
        out,
        out,
        out,
        torch.ones(8),
        out,
        out,
        torch.tensor(slots, dtype=torch.int32),
        state_block_table=torch.zeros((1, 2), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
        start_pos=torch.tensor([0], dtype=torch.int32),
        rope_head_dim=0,
        compress_ratio=4,
        coff=1,
        norm_eps=1e-6,
        storage_block_size=128,
    )
    assert masked.tolist() == expected


@pytest.mark.parametrize(
    ("bias_vl", "replica_table", "expect_pta"),
    [
        (None, None, True),
        (torch.zeros(4), None, False),
        (None, torch.zeros(4, dtype=torch.int32), False),
    ],
)
def test_pta_moe_gating_top_k_hash_dispatch(
    monkeypatch: pytest.MonkeyPatch, bias_vl, replica_table, expect_pta
) -> None:
    pta_op = mock.MagicMock(return_value=("w", "i", None))
    custom_op = mock.MagicMock(return_value=("cw", "ci", None))
    monkeypatch.setattr(torch_npu, "npu_moe_gating_top_k", pta_op, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "moe_gating_top_k_hash", custom_op, raising=False)
    pta_profile = _profile_with_capabilities(HardwareCapability.MOE_GATING_TOP_K_HASH_PTA)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: pta_profile)

    BaseDeviceAdaptor.moe_gating_top_k_hash(
        x=torch.zeros(2, 4),
        k=2,
        bias_vl=bias_vl,
        image_sentinel_lo=129257,
        image_sentinel_count=5,
        expert_replica_routing_table=replica_table,
    )
    assert pta_op.call_count == int(expect_pta)
    assert custom_op.call_count == int(not expect_pta)


def test_delivered_apply_partial_rotary_inplace_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cann_op = mock.MagicMock()
    fallback_op = mock.MagicMock(side_effect=lambda v, c, s, rotary_mode: v + 1)
    monkeypatch.setattr(BaseDeviceAdaptor, "_load_cann_transformer_op", staticmethod(lambda *_a, **_kw: cann_op))
    monkeypatch.setattr(torch_npu, "npu_rotary_mul", fallback_op, raising=False)
    rope_profile = _profile_with_capabilities(HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: rope_profile)

    empty = torch.empty(0, 1, 8)
    assert BaseDeviceAdaptor.apply_partial_rotary_inplace(empty, empty, empty, start=4, end=8) is empty
    cann_op.assert_not_called()

    x = torch.zeros(2, 1, 8)
    cos, sin = torch.ones(2, 1, 1, 4), torch.ones(2, 1, 1, 4)
    BaseDeviceAdaptor.apply_partial_rotary_inplace(x, cos, sin, start=4, end=8)
    cann_op.assert_called_once()

    # Mixed dtype falls back to npu_rotary_mul and updates only the [start:end] slice in place.
    x_bf16 = torch.zeros(2, 1, 8, dtype=torch.bfloat16)
    BaseDeviceAdaptor.apply_partial_rotary_inplace(x_bf16, cos, sin, start=4, end=8)
    fallback_op.assert_called_once()
    assert torch.equal(x_bf16[..., :4], torch.zeros(2, 1, 4, dtype=torch.bfloat16))
    assert torch.equal(x_bf16[..., 4:], torch.ones(2, 1, 4, dtype=torch.bfloat16))


@pytest.mark.parametrize(("delivered", "expected_size"), [(False, 1024), (True, 2048)])
def test_delivered_qli_metadata_buffer_size(
    monkeypatch: pytest.MonkeyPatch, delivered: bool, expected_size: int
) -> None:
    profile = (
        _profile_with_capabilities(HardwareCapability.INDEXER_QUANT_CACHE_DELIVERED)
        if delivered
        else get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(
        torch.npu,
        "get_device_properties",
        lambda _dev: SimpleNamespace(cube_core_num=48, vector_core_num=96),
        raising=False,
    )
    assert A5DeviceAdaptor.get_dsa_lightning_indexer_metadata_buffer_size(torch.device("cpu")) == expected_size


def test_delivered_indexer_quant_scatter_and_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    indexer_quant_cache = mock.MagicMock()
    fake_ops = ModuleType("cann_ops_transformer.ops")
    fake_ops.indexer_quant_cache = indexer_quant_cache  # type: ignore[attr-defined]
    fake_pkg = ModuleType("cann_ops_transformer")
    fake_pkg.ops = fake_ops  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", fake_pkg)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", fake_ops)
    profile = _profile_with_capabilities(HardwareCapability.INDEXER_QUANT_CACHE_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: profile)
    A5DeviceAdaptor._load_indexer_quant_cache.cache_clear()

    kv = torch.zeros((2, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((1, 4, 1, 128), dtype=torch.float8_e4m3fn)
    s_cache = torch.zeros((1, 4, 1, 1), dtype=torch.float32)
    slots = torch.tensor([0, 1], dtype=torch.int32)

    try:
        out_kv, out_scale = A5DeviceAdaptor.indexer_quant_scatter_part1(kv, k_cache, None, slots, s_cache)
        assert out_kv is kv and out_scale is None
        indexer_quant_cache.assert_called_once()
        assert indexer_quant_cache.call_args.kwargs == {"quant_mode": "fp8", "round_scale": False}

        indexer_quant_cache.reset_mock()
        A5DeviceAdaptor.warmup_indexer_quant_scatter(kv, slots)
        indexer_quant_cache.assert_called_once()
        assert indexer_quant_cache.call_args.args[3].tolist() == [-1, -1]
    finally:
        A5DeviceAdaptor._load_indexer_quant_cache.cache_clear()


def test_v41_delivered_mhc_pre_and_post_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.randn(3, 4, 8)
    fn, scale, base = torch.randn(24, 32), torch.randn(3), torch.randn(24)
    post, pre = torch.ones(3, 4), torch.ones(3, 4)
    delivered_pre = mock.MagicMock(return_value=(torch.zeros(3, 8), post, torch.zeros(3, 16), pre, None))
    delivered_post = mock.MagicMock(return_value=x + 1)
    delivered_ops = {"mhc_pre_sinkhorn": delivered_pre, "mhc_post": delivered_post}
    monkeypatch.setattr(
        BaseDeviceAdaptor, "_load_cann_transformer_op", staticmethod(lambda name, **_kw: delivered_ops[name])
    )
    profile = _profile_with_capabilities(HardwareCapability.MHC_V41_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: profile)

    y, actual_post, actual_comb, actual_pre = BaseDeviceAdaptor.mhc_pre_v41(x, fn, scale, base, 4, 20, 1e-6, 1e-5)
    assert delivered_pre.call_args.args[4:] == (4, 20, 1e-5, 1e-6, True)
    assert y.shape == (3, 8)
    assert actual_post is post and actual_pre is pre
    assert actual_comb.shape == (3, 4, 4)

    residual = x
    layer_out = torch.randn(3, 8)
    result = BaseDeviceAdaptor.mhc_post_v41(layer_out, residual, post, actual_comb)
    assert result is delivered_post.return_value
    delivered_post.assert_called_once_with(residual, actual_comb, layer_out, post)

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    with pytest.raises(RuntimeError, match="MHC_V41_DELIVERED"):
        BaseDeviceAdaptor.mhc_pre_v41(x, fn, scale, base, 4, 20, 1e-6, 1e-5)
    with pytest.raises(RuntimeError, match="MHC_V41_DELIVERED"):
        BaseDeviceAdaptor.mhc_post_v41(layer_out, residual, post, actual_comb)


def test_dsa_candidate_filter_contract() -> None:
    assert BaseDeviceAdaptor.supports_dsa_candidate_filter() is True
