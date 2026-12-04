# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.mistral_test_utils import (
    assert_bf16_accuracy,
    mla_inputs,
    ssmax_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mistral.mla_k_rope import try_slice_k_rope
from vllm_ascend.ops.triton.mistral.mla_q import try_ssmax_split_rope

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Production fusion requires A5")

MLA_CASES = [
    (1, 8, torch.bfloat16, False),
    (4, 8, torch.bfloat16, False),
    (8, 8, torch.bfloat16, False),
    (3, 16, torch.float32, True),
    (7, 32, torch.bfloat16, True),
    (8, 64, torch.float32, False),
    (1, 1, torch.float32, False),
    (2, 16, torch.bfloat16, False),
]


@pytest.mark.parametrize("tokens", [1, 4, 8, 9])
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
    if tokens == 9:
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


@pytest.mark.parametrize("kind", ["empty", "too_many_tokens", "query_dtype", "query_layout", "rope_shape"])
def test_mla_query_fallback_preserves_inputs(kind):
    query, _, logs, slope, bias, cosine, sine = mla_inputs(
        9 if kind == "too_many_tokens" else 3, 8, torch.float32, False
    )
    if kind == "empty":
        query = query[:0]
    elif kind == "query_dtype":
        query = query.half()
    elif kind == "query_layout":
        query = query.transpose(0, 1)
    elif kind == "rope_shape":
        cosine = cosine[..., :32]
    args = (query, logs, slope, bias, cosine, sine)
    snapshots = [x.clone() for x in args]
    assert try_ssmax_split_rope(*args) is None
    for value, snapshot in zip(args, snapshots):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["empty", "too_many_tokens", "dtype", "kv_layout", "rope_dtype"])
def test_mla_key_fallback_preserves_inputs(kind):
    _, kv, _, _, _, cosine, sine = mla_inputs(9 if kind == "too_many_tokens" else 3, 8, torch.float32, False)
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


@pytest.mark.parametrize("tokens", [1, 8])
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
