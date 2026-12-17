# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.activation.geglu import geglu

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")


@pytest.mark.parametrize(("rows", "width"), [(512, 12288), (513, 21504), (1024, 24576)])
def test_geglu_rounds_before_multiplication(rows, width):
    x = torch.randn((rows, 2 * width), device="npu", dtype=torch.bfloat16)
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.gelu(gate, approximate="tanh") * up
    torch.testing.assert_close(geglu(x), expected, rtol=0, atol=0)


def test_geglu_finite_bf16_gate():
    gate = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)].repeat(4).reshape(-1, 3072).npu()
    x = torch.cat((gate, torch.ones_like(gate)), dim=-1)
    torch.testing.assert_close(geglu(x), torch.nn.functional.gelu(gate, approximate="tanh"), rtol=0, atol=0)
