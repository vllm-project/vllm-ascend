# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Ascend A3 and A5 operator"
)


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


@pytest.mark.parametrize("rows,q_width,offset", [(1, 4608, 0), (384, 4608, 0), (513, 32, 3)])
def test_fast_concat_qkv_beta_padded_rows(rows, q_width, offset):
    generator = torch.Generator().manual_seed(117)
    qkv = torch.randint(-32768, 32768, (rows, q_width), dtype=torch.int16, generator=generator)
    # There are no padding elements after the last logical row.
    storage = torch.randint(-32768, 32768, (offset + (rows - 1) * 16 + 12,), dtype=torch.int16, generator=generator)
    beta = storage.view(torch.bfloat16).npu().as_strided((rows, 12), (16, 1), offset)
    actual = torch.ops._C_ascend.fast_concat_qkv_beta(qkv.view(torch.bfloat16).npu(), beta)
    expected = torch.cat((qkv, storage.as_strided((rows, 12), (16, 1), offset)), dim=1)
    assert torch.equal(actual.cpu().view(torch.int16), expected)


@pytest.mark.parametrize(
    "rows,q_width,b_width,beta_stride",
    [
        (384, 4608, 12, 12),
        (384, 4608, 12, 16),
        *[
            pytest.param(
                64,
                2304,
                6,
                stride,
                marks=pytest.mark.skipif(
                    get_ascend_device_type() != AscendDeviceType.A3, reason="Six columns require A3"
                ),
            )
            for stride in (6, 16)
        ],
    ],
)
def test_fast_concat_qkv_beta_graph(rows, q_width, b_width, beta_stride):
    op = torch.ops._C_ascend.fast_concat_qkv_beta
    qkv = torch.ones((rows, q_width), device="npu", dtype=torch.bfloat16)
    beta = torch.zeros((rows, beta_stride), device="npu", dtype=torch.bfloat16)[:, :b_width]
    expected = torch.cat((qkv.cpu(), beta.cpu()), dim=1)
    assert torch.equal(op(qkv, beta).cpu(), expected)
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


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 six-column rejection")
@pytest.mark.parametrize("rows", [0, 64])
def test_fast_concat_qkv_beta_rejects_six_columns_on_a5(rows):
    qkv = torch.empty((rows, 2304), device="npu", dtype=torch.bfloat16)
    beta = torch.empty((rows, 16), device="npu", dtype=torch.bfloat16)[:, :6]
    with pytest.raises(RuntimeError, match="six beta columns only on Ascend A3"):
        torch.ops._C_ascend.fast_concat_qkv_beta(qkv, beta)
