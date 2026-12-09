# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mistral.indexer_q import try_fused_indexer_query
from vllm_ascend.ops.triton.mistral.mla_k_rope import try_slice_k_rope
from vllm_ascend.ops.triton.mistral.mla_q import try_ssmax_split_rope

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Production fusion requires A5")


def assert_bf16_accuracy(actual, expected):
    """Apply both BF16 criteria in the Triton contribution guide."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    actual, expected = actual.float(), expected.float()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    error = (actual - expected).abs()
    assert ((error <= 2**-6 + 2**-6 * expected.abs()).float().mean()).item() >= 0.99
    assert error.max().item() <= 1.0


def ssmax_reference(query, log_positions, slope, bias):
    scale = log_positions.to(query.dtype)[:, None] * slope.to(query.dtype)[None, :]
    scale = scale + bias.to(query.dtype)[None, :]
    return query * scale[:, :, None]


def rope_tables(tokens, width=64, padded=False):
    angles = torch.randn(tokens, 1, 1, 32)
    cosine, sine = angles.cos(), angles.sin()
    if width == 64:
        cosine, sine = cosine.repeat(1, 1, 1, 2), sine.repeat(1, 1, 1, 2)
    if padded:
        # Slice on device, preserving the real gathered-table row stride.
        cosine = torch.cat((cosine, cosine), dim=-1).bfloat16().npu()[..., :width]
        sine = torch.cat((sine, sine), dim=-1).bfloat16().npu()[..., :width]
    else:
        cosine, sine = cosine.bfloat16().npu(), sine.bfloat16().npu()
    return cosine, sine


def mla_inputs(tokens, heads, scalar_dtype, padded):
    torch.manual_seed(1024)
    query = torch.randn(tokens, heads, 128).bfloat16().npu()
    kv = torch.randn(tokens, 1, 1, 576).bfloat16().npu()
    log_positions = torch.arange(16384, 16384 + tokens).add(1).float().log().to(scalar_dtype).npu()
    slope = (0.02 + torch.rand(heads) * 0.08).to(scalar_dtype).npu()
    bias = (0.8 + torch.rand(heads) * 0.4).to(scalar_dtype).npu()
    cosine, sine = rope_tables(tokens, padded=padded)
    return query, kv, log_positions, slope, bias, cosine, sine


def indexer_inputs(tokens, packed, width, scalar_dtype, padded):
    torch.manual_seed(1024)
    log_dtype, parameter_dtype = scalar_dtype if isinstance(scalar_dtype, tuple) else (scalar_dtype, scalar_dtype)
    query, _, logs, slope, bias, _, _ = mla_inputs(tokens, 32, log_dtype, False)
    slope, bias = slope.to(parameter_dtype), bias.to(parameter_dtype)
    weights = torch.randn(tokens, 160 if packed else 32).bfloat16().npu()[:, :32]
    cosine, sine = rope_tables(tokens, width, padded)
    return query, weights, logs, slope, bias, cosine, sine


MLA_CASES = [
    (1, 8, torch.bfloat16, False),
    (4, 8, torch.bfloat16, False),
    (8, 8, torch.bfloat16, False),
    (3, 16, torch.float32, True),
    (7, 32, torch.bfloat16, True),
    (8, 64, torch.float32, False),
    (1, 1, torch.float32, False),
    (2, 16, torch.bfloat16, False),
    (12, 16, torch.bfloat16, False),
    (16, 64, torch.float32, True),
]


@pytest.mark.parametrize("tokens", [1, 4, 8, 9, 12, 16, 17])
def test_mistral_mla_decode_fusions_match_reference(tokens):
    ssmax = pytest.importorskip("vllm.models.mistral.amd.ssmax")
    torch.manual_seed(1024)
    heads = 8
    scaling = ssmax.SSMaxScaling(heads, tp_sharded=False).npu().bfloat16()
    with torch.no_grad():
        scaling.s.copy_(0.02 + torch.rand_like(scaling.s) * 0.08)
        scaling.b.copy_(0.8 + torch.rand_like(scaling.b) * 0.4)
    query = torch.randn(tokens, heads, 128, dtype=torch.bfloat16, device="npu")
    kv = torch.randn(tokens, 1, 1, 576, dtype=torch.bfloat16, device="npu")
    log_positions = torch.arange(16384, 16384 + tokens, dtype=torch.float32, device="npu").add(1).log()
    angles = torch.randn(tokens, 1, 1, 32, device="npu")
    cos = angles.cos().repeat(1, 1, 1, 2).bfloat16()
    sin = angles.sin().repeat(1, 1, 1, 2).bfloat16()

    actual_query = try_ssmax_split_rope(query, log_positions, scaling.s, scaling.b, cos, sin)
    actual_key = try_slice_k_rope(kv, cos, sin)
    if tokens == 17:
        assert actual_query is None
        assert actual_key is None
        return

    expected_query = query.clone()
    expected_query[..., 64:] = torch_npu.npu_interleave_rope(query[..., 64:].unsqueeze(2), cos, sin).squeeze(2)
    expected_nope, expected_query_pe = scaling(expected_query, log_positions).split(64, dim=-1)
    expected_key = torch_npu.npu_interleave_rope(kv[..., 512:], cos, sin)
    assert actual_query is not None and actual_key is not None
    torch.testing.assert_close(actual_query[0], expected_nope, rtol=0, atol=0)
    torch.testing.assert_close(actual_query[1], expected_query_pe, rtol=0, atol=0)
    torch.testing.assert_close(actual_key, expected_key, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,heads,scalar_dtype,padded", MLA_CASES)
def test_mla_layouts_and_input_immutability(tokens, heads, scalar_dtype, padded):
    args = mla_inputs(tokens, heads, scalar_dtype, padded)
    query, kv, logs, slope, bias, cosine, sine = args
    snapshots = [x.clone() for x in args]
    result = try_ssmax_split_rope(query, logs, slope, bias, cosine, sine)
    actual_key = try_slice_k_rope(kv, cosine, sine)
    assert result is not None and actual_key is not None
    rotated = torch_npu.npu_interleave_rope(query[..., 64:].unsqueeze(2), cosine, sine).squeeze(2)
    expected = ssmax_reference(torch.cat((query[..., :64], rotated), dim=-1), logs, slope, bias)
    assert_bf16_accuracy(result[0], expected[..., :64])
    assert_bf16_accuracy(result[1], expected[..., 64:])
    assert_bf16_accuracy(actual_key, torch_npu.npu_interleave_rope(kv[..., 512:], cosine, sine))
    assert all(x.is_contiguous() for x in (*result, actual_key))
    for value, snapshot in zip(args, snapshots):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind",
    [
        "empty",
        "too_many_tokens",
        "query_dtype",
        "query_layout",
        "rope_shape",
        "logs_dtype",
        "slope_dtype",
        "bias_dtype",
    ],
)
def test_mla_query_fallback_preserves_inputs(kind):
    query, _, logs, slope, bias, cosine, sine = mla_inputs(
        17 if kind == "too_many_tokens" else 3, 8, torch.float32, False
    )
    if kind == "empty":
        query = query[:0]
    elif kind == "query_dtype":
        query = query.half()
    elif kind == "query_layout":
        shape = query.shape
        query = query.transpose(0, 1).contiguous().transpose(0, 1)
        assert query.shape == shape and not query.is_contiguous()
    elif kind == "rope_shape":
        cosine = cosine[..., :32]
    elif kind == "logs_dtype":
        logs = logs.half()
    elif kind == "slope_dtype":
        slope = slope.half()
    elif kind == "bias_dtype":
        bias = bias.half()
    args = (query, logs, slope, bias, cosine, sine)
    snapshots = [x.clone() for x in args]
    assert try_ssmax_split_rope(*args) is None
    for value, snapshot in zip(args, snapshots):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["empty", "too_many_tokens", "dtype", "kv_layout", "rope_dtype"])
def test_mla_key_fallback_preserves_inputs(kind):
    _, kv, _, _, _, cosine, sine = mla_inputs(17 if kind == "too_many_tokens" else 3, 8, torch.float32, False)
    if kind == "empty":
        kv = kv[:0]
    elif kind == "dtype":
        kv = kv.half()
    elif kind == "kv_layout":
        kv = torch.zeros((3, 1, 1, 1152), dtype=torch.bfloat16, device="npu")[..., ::2]
    elif kind == "rope_dtype":
        cosine = cosine.float()
    args = (kv, cosine, sine)
    snapshots = [x.clone() for x in args]
    assert try_slice_k_rope(*args) is None
    for value, snapshot in zip(args, snapshots):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 8, 12, 16])
def test_query_and_key_graph_replay_reads_updated_inputs(tokens):
    query, kv, logs, slope, bias, cosine, sine = mla_inputs(tokens, 8, torch.float32, False)
    for _ in range(2):
        try_ssmax_split_rope(query, logs, slope, bias, cosine, sine)
        try_slice_k_rope(kv, cosine, sine)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual_query = try_ssmax_split_rope(query, logs, slope, bias, cosine, sine)
        actual_key = try_slice_k_rope(kv, cosine, sine)
    assert actual_query is not None and actual_key is not None
    for delta in (0.25, -0.5):
        query.add_(delta)
        kv.add_(delta)
        logs.add_(delta)
        graph.replay()
        torch.npu.synchronize()
        rotated = torch_npu.npu_interleave_rope(query[..., 64:].unsqueeze(2), cosine, sine).squeeze(2)
        expected = ssmax_reference(torch.cat((query[..., :64], rotated), dim=-1), logs, slope, bias)
        assert_bf16_accuracy(actual_query[0], expected[..., :64])
        assert_bf16_accuracy(actual_query[1], expected[..., 64:])
        assert_bf16_accuracy(actual_key, torch_npu.npu_interleave_rope(kv[..., 512:], cosine, sine))


# 32 local indexer heads, width 128, RoPE 64: the production FP8-indexer layout.
# Token counts exercise both head tilings, the vector-core boundary and a tail.
INDEXER_CASES = [
    (1, False, 64, torch.float32, False),
    (1, True, 64, torch.float32, False),
    (3, True, 32, torch.bfloat16, True),
    (8, True, 64, torch.float32, False),
    (64, False, 32, torch.bfloat16, False),
    (128, True, 64, torch.float32, True),
    (129, False, 64, torch.bfloat16, True),
    (512, True, 32, torch.float32, False),
    (8, True, 64, (torch.float32, torch.bfloat16), False),
    (8192, True, 32, torch.float32, False),
]


@pytest.mark.parametrize("tokens,packed,width,scalar_dtype,padded", INDEXER_CASES)
def test_indexer_query_matches_reference(tokens, packed, width, scalar_dtype, padded):
    args = indexer_inputs(tokens, packed, width, scalar_dtype, padded)
    query, weights, logs, slope, bias, cosine, sine = args
    before = [x.clone() for x in args]
    result = try_fused_indexer_query(*args)
    assert result is not None
    actual, actual_weights = result
    scaled = ssmax_reference(query, logs, slope, bias)
    # npu_interleave_rope emits split halves; the indexer consumes adjacent pairs.
    if width == 32:
        cosine, sine = cosine.repeat(1, 1, 1, 2), sine.repeat(1, 1, 1, 2)
    rotated = torch_npu.npu_interleave_rope(scaled[..., :64].unsqueeze(2), cosine, sine).squeeze(2)
    expected = torch.cat((torch.stack(rotated.chunk(2, dim=-1), dim=-1).flatten(-2), scaled[..., 64:]), dim=-1)
    assert_bf16_accuracy(actual, expected)
    torch.testing.assert_close(actual_weights, weights, rtol=0, atol=0)
    assert actual.is_contiguous() and actual_weights.is_contiguous()
    # A single-row stride-160 view is logically contiguous and can be aliased.
    assert (actual_weights.data_ptr() == weights.data_ptr()) == weights.is_contiguous()
    for value, snapshot in zip(args, before):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["empty", "dtype", "query_layout", "heads", "weights_layout", "logs_dtype"])
def test_indexer_fallback_has_no_side_effects(kind):
    args = list(indexer_inputs(3, False, 64, torch.float32, False))
    if kind == "empty":
        args[0] = args[0][:0]
    elif kind == "dtype":
        args[0] = args[0].half()
    elif kind == "query_layout":
        query = args[0]
        args[0] = query.transpose(0, 1).contiguous().transpose(0, 1)
        assert args[0].shape == query.shape and not args[0].is_contiguous()
    elif kind == "heads":
        args[0] = args[0][:, :16]
    elif kind == "weights_layout":
        args[1] = torch.zeros((3, 33), dtype=torch.bfloat16, device="npu")[:, :32]
    else:
        args[2] = args[2].long()
    before = [x.clone() for x in args]
    assert try_fused_indexer_query(*args) is None
    for value, snapshot in zip(args, before):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


def test_indexer_graph_replay_updates_query_and_packed_weights():
    args = indexer_inputs(8, True, 64, torch.float32, False)
    query, weights, logs, slope, bias, cosine, sine = args
    for _ in range(2):
        try_fused_indexer_query(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = try_fused_indexer_query(*args)
    assert actual is not None
    for delta in (0.25, -0.5):
        query.add_(delta)
        weights.add_(delta)
        logs.add_(delta)
        graph.replay()
        torch.npu.synchronize()
        scaled = ssmax_reference(query, logs, slope, bias)
        rotated = torch_npu.npu_interleave_rope(scaled[..., :64].unsqueeze(2), cosine, sine).squeeze(2)
        expected = torch.cat((torch.stack(rotated.chunk(2, dim=-1), dim=-1).flatten(-2), scaled[..., 64:]), dim=-1)
        assert_bf16_accuracy(actual[0], expected)
        torch.testing.assert_close(actual[1], weights, rtol=0, atol=0)
