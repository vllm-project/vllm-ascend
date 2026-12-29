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
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mistral.mla_k_rope import slice_k_rope

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Production fusion requires A5")


def key_inputs(tokens, padded=False):
    torch.manual_seed(1024)
    kv = torch.randn(tokens, 1, 1, 576).bfloat16().npu()
    return kv, *rope_tables(tokens, padded=padded)


def key_reference(kv, cosine, sine):
    return torch_npu.npu_interleave_rope(kv[..., 512:], cosine, sine)


@pytest.mark.parametrize("tokens", [1, 16, 17, 128, 129])
def test_mla_key_matches_native_rope(tokens):
    args = key_inputs(tokens)
    expected = key_reference(*args)
    actual = DeviceOperator.mistral_mla_key_rope(
        *args, kv_lora_rank=512, cache_dtype=torch.float8_e4m3fn, full_decode=True
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,padded", [(1, False), (8, False), (3, True), (7, True), (16, True)])
def test_mla_key_layouts_and_input_immutability(tokens, padded):
    args = key_inputs(tokens, padded)
    snapshots = tuple(x.clone() for x in args)
    actual = slice_k_rope(*args)
    assert_bf16_accuracy(actual, key_reference(*args))
    assert actual.is_contiguous()
    torch.testing.assert_close(args, snapshots, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [12, 16, 128])
def test_mla_key_graph_replay_reads_updated_inputs(tokens):
    args = key_inputs(tokens)
    kv, *_ = args
    for _ in range(2):
        slice_k_rope(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = slice_k_rope(*args)
    for delta in (0.25, -0.5):
        kv.add_(delta)
        graph.replay()
        torch.npu.synchronize()
        assert_bf16_accuracy(actual, key_reference(*args))
