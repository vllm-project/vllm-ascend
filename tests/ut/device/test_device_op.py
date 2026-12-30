import math
from dataclasses import replace
from types import SimpleNamespace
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


def test_delivered_sparse_flash_attention_op_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    sfa_out = torch.ones(2, 4, 8)
    qsfa_out = torch.full((2, 4, 8), 2.0)
    lse_dummy = torch.empty(0)
    delivered_sfa = mock.MagicMock(return_value=(sfa_out, lse_dummy, lse_dummy))
    delivered_qsfa = mock.MagicMock(return_value=(qsfa_out, lse_dummy, lse_dummy))
    custom_sfa = object()
    custom_qsfa = object()
    pta_qsfa = mock.MagicMock()
    monkeypatch.setattr(
        device_op,
        "cann_transformer_ops",
        lambda: SimpleNamespace(
            sparse_flash_attention=delivered_sfa,
            kv_quant_sparse_flash_attention=delivered_qsfa,
        ),
    )
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", custom_sfa, raising=False)
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_kv_quant_sparse_flash_attention_vllm",
        custom_qsfa,
        raising=False,
    )
    monkeypatch.setattr(torch_npu, "npu_kv_quant_sparse_flash_attention", pta_qsfa, raising=False)

    delivered_profile = _profile_with_capabilities(
        HardwareCapability.SPARSE_FLASH_ATTENTION_DELIVERED,
        HardwareCapability.KV_QUANT_SPARSE_FLASH_ATTENTION_DELIVERED,
    )
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: delivered_profile)
    assert device_op.get_sparse_flash_attention_op() is delivered_sfa
    assert device_op.get_kv_quant_sparse_flash_attention_op() is delivered_qsfa

    sfa_impl = SimpleNamespace(scale=1.0, qk_rope_head_dim=64, is_kimi_k31=False, use_glm_int8_qsfa=False)
    attn_meta = SimpleNamespace(block_table=torch.zeros(1, 2, dtype=torch.int32))
    ql_nope = torch.zeros(2, 4, 8, dtype=torch.bfloat16)
    q_pe = torch.zeros(2, 4, 64, dtype=torch.bfloat16)
    topk = torch.zeros(2, 1, 16, dtype=torch.int32)
    seq_q = torch.tensor([2], dtype=torch.int32)
    seq_k = torch.tensor([2], dtype=torch.int32)

    # Non-quantized path unpacks 3-tuple (out, softmax_max, softmax_sum) -> out.
    out = BaseDeviceAdaptor.execute_sparse_flash_attention_process(
        sfa_impl,
        ql_nope,
        q_pe,
        (torch.zeros(1, 16, 1, 8, dtype=torch.bfloat16), torch.zeros(1, 16, 1, 64, dtype=torch.bfloat16)),
        topk,
        attn_meta,
        seq_q,
        seq_k,
    )
    assert out is sfa_out
    delivered_sfa.assert_called_once()

    # Quantized path routes non-Kimi/non-GLM calls to delivered QSFA rather than PTA and unpacks 3-tuple.
    out_q = BaseDeviceAdaptor.execute_sparse_flash_attention_process(
        sfa_impl,
        ql_nope,
        q_pe,
        (torch.zeros(1, 16, 1, 72, dtype=torch.int8),),
        topk,
        attn_meta,
        seq_q,
        seq_k,
    )
    assert out_q is qsfa_out
    delivered_qsfa.assert_called_once()
    pta_qsfa.assert_not_called()

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    assert device_op.get_sparse_flash_attention_op() is custom_sfa
    assert device_op.get_kv_quant_sparse_flash_attention_op() is custom_qsfa


@pytest.mark.parametrize("prepared_in_builder", [False, True])
def test_delivered_bf16_lightning_indexer_dispatch(monkeypatch: pytest.MonkeyPatch, prepared_in_builder: bool) -> None:
    metadata_tensor = torch.zeros(2048, dtype=torch.int32)
    expected_indices = torch.zeros((2, 1, 16), dtype=torch.int32)
    li_meta_op = mock.MagicMock(return_value=metadata_tensor)
    li_op = mock.MagicMock(return_value=(expected_indices, None))

    delivered_profile = _profile_with_capabilities(HardwareCapability.LIGHTNING_INDEXER_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: delivered_profile)
    monkeypatch.setattr(
        device_op,
        "cann_transformer_ops",
        lambda: SimpleNamespace(lightning_indexer_metadata=li_meta_op, lightning_indexer=li_op),
    )

    spec = SimpleNamespace(cache_sparse_li_c4=False, cache_sparse_li_c8=False, dtype=torch.bfloat16)
    hf_config = SimpleNamespace(index_n_heads=4, index_head_dim=8, index_topk=16)
    config = A5DeviceAdaptor.get_indexer_metadata_config(spec, hf_config)
    assert config == QLIMetadataConfig(4, 8, None, topk=16)

    q_li = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, 16, 1, 8), dtype=torch.bfloat16)
    weights = torch.ones((2, 4), dtype=torch.bfloat16)
    actual_q = torch.tensor([2], dtype=torch.int32)
    actual_k = torch.tensor([2], dtype=torch.int32)
    prepared = (
        QLIMetadataBuffers(config, max_num_reqs=4).build(
            0, torch.tensor([0, 2], dtype=torch.int32), actual_k, BaseDeviceAdaptor.get_bf16_indexer_metadata_op()
        )
        if prepared_in_builder
        else None
    )
    attn_metadata = SimpleNamespace(block_table=torch.zeros((1, 2), dtype=torch.int32), qli_inputs=prepared)

    for _ in range(3):
        out = A5DeviceAdaptor.indexer_select_post_process(
            q_li,
            None,
            None,
            weights,
            (k_cache,),
            0,
            1,
            attn_metadata,
            actual_q,
            actual_k,
            False,
            False,
            True,
            topk=16,
        )
        assert out is expected_indices

    assert li_meta_op.call_count == (1 if prepared_in_builder else 3)
    assert "quant_mode" not in li_meta_op.call_args.kwargs
    assert li_meta_op.call_args.kwargs["layout_k"] == "PA_BBND"
    assert li_meta_op.call_args.kwargs["num_heads_q"] == 4
    assert li_meta_op.call_args.kwargs["num_heads_k"] == 1
    assert li_op.call_count == 3
    assert li_op.call_args.args[2].dtype == torch.float32
    if prepared is not None:
        assert li_op.call_args.kwargs["metadata"] is prepared.metadata
    assert li_op.call_args.kwargs["return_value"] == 0


def test_delivered_swiglu_group_quant_device_operator_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    delivered_op = mock.MagicMock(return_value=("q", "s", None))
    custom_op = mock.MagicMock(return_value=("cq", "cs", None))
    fake_mod = ModuleType("cann_ops_nn")
    fake_mod.swiglu_group_quant = delivered_op  # type: ignore[attr-defined]
    x = torch.zeros((2, 16), dtype=torch.bfloat16)

    monkeypatch.setitem(sys.modules, "cann_ops_nn", fake_mod)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_swiglu_group_quant", custom_op, raising=False)

    delivered_profile = _profile_with_capabilities(HardwareCapability.SWIGLU_GROUP_QUANT_DELIVERED)
    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: delivered_profile)
    assert BaseDeviceAdaptor.has_swiglu_group_quant() is True
    assert BaseDeviceAdaptor.swiglu_group_quant(x, clamp_value=0.0) == ("q", "s", None)
    delivered_op.assert_called_once_with(
        x, group_index=None, dst_type=292, quant_mode=1, round_scale=True, clamp_limit=-1.0
    )
    delivered_op.reset_mock()
    BaseDeviceAdaptor.swiglu_group_quant(x, clamp_value=7.0)
    assert delivered_op.call_args.kwargs["clamp_limit"] == 7.0
    custom_op.assert_not_called()

    monkeypatch.setattr(device_op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    assert BaseDeviceAdaptor.swiglu_group_quant(x, clamp_value=0.0) == ("cq", "cs", None)
    custom_op.assert_called_once()
