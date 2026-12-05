# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.kimi_kda import _pack_qkv_beta
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.fixture(scope="module", autouse=True)
def load_custom_ops():
    assert enable_custom_op(), "Failed to load vLLM-Ascend native operators"


@pytest.mark.parametrize(
    "rows,qkv_width,beta_width",
    [(0, 4608, 12), (128, 4608, 12), (513, 4608, 12), (3, 16, 14), (449, 7168, 512)],
)
def test_fast_concat_qkv_beta(rows, qkv_width, beta_width):
    generator = torch.Generator().manual_seed(7)
    qkv = torch.randn((rows, qkv_width), generator=generator).to(torch.bfloat16)
    beta = torch.randn((rows, beta_width), generator=generator).to(torch.bfloat16)

    actual = torch.ops._C_ascend.fast_concat_qkv_beta(qkv.npu(), beta.npu())

    torch.testing.assert_close(actual.cpu(), torch.cat((qkv, beta), dim=-1), rtol=0, atol=0)


def test_fast_concat_qkv_beta_rejects_unsupported_width():
    qkv = torch.zeros((1, 16), dtype=torch.bfloat16, device="npu")
    beta = torch.zeros((1, 10), dtype=torch.bfloat16, device="npu")
    with pytest.raises(RuntimeError, match="fast_concat_qkv_beta unsupported width"):
        torch.ops._C_ascend.fast_concat_qkv_beta(qkv, beta)


def test_fast_concat_qkv_beta_rejects_mixed_devices():
    qkv = torch.zeros((1, 16), dtype=torch.bfloat16, device="npu")
    beta = torch.zeros((1, 12), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(RuntimeError, match="same NPU device"):
        torch.ops._C_ascend.fast_concat_qkv_beta(qkv, beta)


@pytest.mark.parametrize("rows,qkv_width,beta_width", [(449, 7152, 528), (513, 16, 7664)])
def test_fast_concat_qkv_beta_packs_wide_shapes_with_native_op(monkeypatch, rows, qkv_width, beta_width):
    qkv = torch.ones((rows, qkv_width), dtype=torch.bfloat16, device="npu")
    beta = torch.full((rows, beta_width), 2, dtype=torch.bfloat16, device="npu")
    op = torch.ops._C_ascend.fast_concat_qkv_beta
    calls = []

    def record_native(qkv, beta):
        calls.append(qkv.shape)
        return op(qkv, beta)

    monkeypatch.setattr(torch.ops._C_ascend, "fast_concat_qkv_beta", record_native)
    torch.testing.assert_close(_pack_qkv_beta(qkv, beta), torch.cat((qkv, beta), dim=-1), rtol=0, atol=0)
    assert calls == [qkv.shape]
