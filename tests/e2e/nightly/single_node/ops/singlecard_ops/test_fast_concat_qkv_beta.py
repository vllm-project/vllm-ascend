# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Ascend 950 operator")


@pytest.mark.parametrize("rows,q_width,b_width", [(0, 4608, 12), (17, 32, 14), (384, 4608, 12), (513, 7168, 512)])
def test_fast_concat_qkv_beta(rows, q_width, b_width):
    generator = torch.Generator().manual_seed(117)
    qkv = torch.randint(-32768, 32768, (rows, q_width), dtype=torch.int16, generator=generator).view(torch.bfloat16)
    beta = torch.randint(-32768, 32768, (rows, b_width * 2), dtype=torch.int16, generator=generator)
    beta = beta.view(torch.bfloat16).npu()[:, ::2]
    actual = torch.ops._C_ascend.fast_concat_qkv_beta(qkv.npu(), beta)
    expected = torch.cat((qkv, beta.cpu()), dim=1)
    assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
    meta = torch.ops._C_ascend.fast_concat_qkv_beta(qkv.to("meta"), beta.to("meta"))
    assert meta.shape == actual.shape and meta.is_contiguous()


def test_fast_concat_qkv_beta_graph():
    op = torch.ops._C_ascend.fast_concat_qkv_beta
    qkv = torch.ones((384, 4608), device="npu", dtype=torch.bfloat16)
    beta = torch.zeros((384, 12), device="npu", dtype=torch.bfloat16)
    op(qkv, beta)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = op(qkv, beta)
    for value in (2, -3):
        beta.fill_(value)
        graph.replay()
        assert torch.equal(result.cpu(), torch.cat((qkv.cpu(), beta.cpu()), dim=1))


def test_fast_concat_qkv_beta_invalid_layout():
    op = torch.ops._C_ascend.fast_concat_qkv_beta
    qkv = torch.empty((2, 32), device="npu", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="unsupported width"):
        op(qkv, torch.empty((2, 13), device="npu", dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="same NPU"):
        op(qkv, torch.empty((2, 12), dtype=torch.bfloat16))
