# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.gate_dynamic_mx_quant import gate_dynamic_mx_quant
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("rows,width", [(1, 64), (6, 4096)])
@torch.inference_mode()
def test_gate_quant_matches_rounded_max_exponent_reference(rows, width):
    generator = torch.Generator().manual_seed(1024)
    value = (torch.randint(-8, 9, (rows, width), generator=generator).float() / 8).bfloat16().npu()
    logits = (torch.randint(-16, 17, (rows, width), generator=generator).float() / 4).bfloat16().npu()
    before = value.clone(), logits.clone()
    reference, scales = torch_npu.npu_dynamic_mx_quant(
        value * logits.sigmoid(), dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT
    )
    actual, actual_scales = gate_dynamic_mx_quant(value, logits)
    torch.testing.assert_close(actual.view(torch.uint8).cpu(), reference.view(torch.uint8).cpu(), rtol=0, atol=0)
    torch.testing.assert_close(actual_scales.view(torch.uint8).cpu(), scales.view(torch.uint8).cpu(), rtol=0, atol=0)
    for current, original in zip((value, logits), before):
        torch.testing.assert_close(current, original, rtol=0, atol=0)
    invalid = torch.zeros(1, 96, dtype=torch.bfloat16, device="npu")
    with pytest.raises(ValueError, match="width divisible by 64"):
        gate_dynamic_mx_quant(invalid, invalid)
