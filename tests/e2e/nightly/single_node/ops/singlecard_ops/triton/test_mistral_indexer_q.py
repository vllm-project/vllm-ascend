# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.mistral_test_utils import (
    assert_bf16_accuracy,
    indexer_inputs,
    ssmax_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mistral_indexer_q import try_fused_indexer_query

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Production fusion requires A5")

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
        args[0] = args[0].transpose(0, 1)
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
