# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.fixture(scope="module", autouse=True)
def load_custom_ops():
    assert enable_custom_op(), "Failed to load vLLM-Ascend native operators"


@pytest.mark.parametrize("rows,qkv_width,beta_width", [(0, 4608, 12), (128, 4608, 12), (513, 4608, 12), (3, 16, 14)])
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
