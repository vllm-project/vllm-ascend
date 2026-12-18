# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.mistral_fusion_test_utils import (
    assert_bf16_accuracy,
    query_inputs,
    rope_tables,
    ssmax_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mistral.mla_q import ssmax_split_rope

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Production fusion requires A5")


def mla_inputs(tokens, heads, scalar_dtype, padded):
    torch.manual_seed(1024)
    return (*query_inputs(tokens, heads, scalar_dtype), *rope_tables(tokens, padded=padded))


def mla_reference(query, logs, slope, bias, cosine, sine):
    rotated = torch_npu.npu_interleave_rope(query[..., 64:].unsqueeze(2), cosine, sine).squeeze(2)
    return ssmax_reference(torch.cat((query[..., :64], rotated), dim=-1), logs, slope, bias).split(64, dim=-1)


MLA_CASES = [
    (1, 1, torch.float32, False),
    (8, 8, torch.bfloat16, False),
    (3, 16, torch.float32, True),
    (7, 32, torch.bfloat16, True),
    (16, 64, torch.float32, True),
]


@pytest.mark.parametrize("tokens", [1, 16, 17, 128])
def test_mla_query_matches_upstream_ssmax(tokens):
    ssmax = pytest.importorskip("vllm.models.mistral.amd.ssmax")
    torch.manual_seed(1024)
    heads = 8
    scaling = ssmax.SSMaxScaling(heads, tp_sharded=False).npu().bfloat16()
    with torch.no_grad():
        scaling.s.copy_(0.02 + torch.rand_like(scaling.s) * 0.08)
        scaling.b.copy_(0.8 + torch.rand_like(scaling.b) * 0.4)
    query = torch.randn(tokens, heads, 128, dtype=torch.bfloat16, device="npu")
    log_positions = torch.arange(16384, 16384 + tokens, dtype=torch.float32, device="npu").add(1).log()
    angles = torch.randn(tokens, 1, 1, 32, device="npu")
    cos = angles.cos().repeat(1, 1, 1, 2).bfloat16()
    sin = angles.sin().repeat(1, 1, 1, 2).bfloat16()

    expected_query = query.clone()
    expected_query[..., 64:] = torch_npu.npu_interleave_rope(query[..., 64:].unsqueeze(2), cos, sin).squeeze(2)
    expected_nope, expected_query_pe = scaling(expected_query, log_positions).split(64, dim=-1)
    actual_query = DeviceOperator.mistral_mla_query(
        query,
        log_positions,
        scaling.s,
        scaling.b,
        cos,
        sin,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        use_rope=True,
        decode_only=True,
    )
    torch.testing.assert_close(actual_query[0], expected_nope, rtol=0, atol=0)
    torch.testing.assert_close(actual_query[1], expected_query_pe, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,heads,scalar_dtype,padded", MLA_CASES)
def test_mla_query_layouts_and_input_immutability(tokens, heads, scalar_dtype, padded):
    args = mla_inputs(tokens, heads, scalar_dtype, padded)
    snapshots = tuple(x.clone() for x in args)
    actual = ssmax_split_rope(*args)
    for value, expected in zip(actual, mla_reference(*args)):
        assert_bf16_accuracy(value, expected)
        assert value.is_contiguous()
    torch.testing.assert_close(args, snapshots, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [12, 16])
def test_mla_query_graph_replay_reads_updated_inputs(tokens):
    args = mla_inputs(tokens, 8, torch.float32, False)
    query, logs, *_ = args
    for _ in range(2):
        ssmax_split_rope(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = ssmax_split_rope(*args)
    for delta in (0.25, -0.5):
        query.add_(delta)
        logs.add_(delta)
        graph.replay()
        torch.npu.synchronize()
        for value, expected in zip(actual, mla_reference(*args)):
            assert_bf16_accuracy(value, expected)
