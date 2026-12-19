# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.prefill_gate import try_gate
from vllm_ascend.ops.triton.qwen_c8 import gate_qfa_output
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Large prefill gate on Ascend 950")
@pytest.mark.parametrize("rows,dim", [(2560, 4096), (1025, 1024), (2049, 2048), (367, 8192)])
def test_shared_gate(rows, dim):
    init_device_properties_triton()
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device="npu")
    gate = torch.randn(rows, 1, dtype=x.dtype, device=x.device)
    assert torch.equal(try_gate(x, gate), x * gate.sigmoid())
    assert try_gate(x[:1], gate[:1]) is None
    assert try_gate(x, gate.expand_as(x)) is None


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Large prefill gate on Ascend 950")
@pytest.mark.parametrize("rows", [1025, 13312, 20480])
def test_attention_gate(rows):
    init_device_properties_triton()
    x = torch.randn(rows, 4, 256, dtype=torch.bfloat16, device="npu")
    gate = torch.randn(rows + 3, 1024, dtype=x.dtype, device=x.device)
    out = torch.full((rows + 3, 4, 256), 17, dtype=x.dtype, device=x.device)
    expected = out.clone()
    gate_qfa_output(x, gate, expected)
    assert try_gate(x, gate, out) is out
    assert torch.equal(expected, out)
