# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="DeepGEMM MXFP8 staging requires A5")
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("tokens", [0, 1, 65])
@torch.inference_mode()
def test_dynamic_mx_quant_writes_caller_storage(tokens):
    x = torch.randn(tokens, 256, dtype=torch.bfloat16, device="npu")
    output = torch.empty(tokens, 256, dtype=torch.float8_e4m3fn, device="npu")
    scales = torch.empty(tokens, 4, 2, dtype=torch.uint8, device="npu")
    addresses = output.data_ptr(), scales.data_ptr()
    for factor in (1.0, 2.0):
        current = x * factor
        torch.ops._C_ascend.dynamic_mx_quant_out(current, output, scales)
        assert (output.data_ptr(), scales.data_ptr()) == addresses
        if tokens:
            expected, expected_scales = torch_npu.npu_dynamic_mx_quant(
                current, dst_type=torch.float8_e4m3fn, round_mode="rint", scale_alg=0
            )
            torch.testing.assert_close(output.float(), expected.float(), rtol=0, atol=0)
            torch.testing.assert_close(scales, expected_scales.view(torch.uint8), rtol=0, atol=0)
