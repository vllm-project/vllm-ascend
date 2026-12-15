# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.mistral_fusion_test_utils import (
    assert_bf16_accuracy,
    rope_tables,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mistral.mla_k_rope import try_slice_k_rope

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Production fusion requires A5")


def key_inputs(tokens, padded=False):
    torch.manual_seed(1024)
    kv = torch.randn(tokens, 1, 1, 576).bfloat16().npu()
    return kv, *rope_tables(tokens, padded=padded)


def key_reference(kv, cosine, sine):
    return torch_npu.npu_interleave_rope(kv[..., 512:], cosine, sine)


@pytest.mark.parametrize("tokens", [1, 16, 17])
def test_mla_key_matches_native_rope(tokens):
    args = key_inputs(tokens)
    actual = try_slice_k_rope(*args)
    if tokens == 17:
        assert actual is None
        return

    assert actual is not None
    torch.testing.assert_close(actual, key_reference(*args), rtol=0, atol=0)


@pytest.mark.parametrize("tokens,padded", [(1, False), (8, False), (3, True), (7, True), (16, True)])
def test_mla_key_layouts_and_input_immutability(tokens, padded):
    args = key_inputs(tokens, padded)
    snapshots = tuple(x.clone() for x in args)
    actual = try_slice_k_rope(*args)
    assert actual is not None
    assert_bf16_accuracy(actual, key_reference(*args))
    assert actual.is_contiguous()
    torch.testing.assert_close(args, snapshots, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["empty", "too_many_tokens", "dtype", "kv_layout", "rope_dtype"])
def test_mla_key_fallback_preserves_inputs(kind):
    kv, cosine, sine = key_inputs(17 if kind == "too_many_tokens" else 3)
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


@pytest.mark.parametrize("tokens", [12, 16])
def test_mla_key_graph_replay_reads_updated_inputs(tokens):
    args = key_inputs(tokens)
    kv, *_ = args
    for _ in range(2):
        try_slice_k_rope(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = try_slice_k_rope(*args)
    assert actual is not None
    for delta in (0.25, -0.5):
        kv.add_(delta)
        graph.replay()
        torch.npu.synchronize()
        assert_bf16_accuracy(actual, key_reference(*args))
