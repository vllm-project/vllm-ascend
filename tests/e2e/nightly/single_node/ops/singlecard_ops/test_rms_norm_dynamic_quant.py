# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="This fixture validates the A3 RMSNorm dynamic quantization path",
)
def test_rms_norm_dynamic_quant():
    enable_custom_op()
    generator = torch.Generator().manual_seed(20260917)
    x = torch.randn((64, 7168), generator=generator).to(torch.bfloat16)
    gamma = (0.5 + torch.rand((7168,), generator=generator)).to(torch.bfloat16)
    epsilon = 1e-6

    normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + epsilon)
    normalized = normalized * gamma.float()
    expected_scale = normalized.abs().amax(dim=-1) / 127
    expected = (normalized / expected_scale[:, None]).round().clamp(-128, 127).to(torch.int8)

    output, scale = torch.ops._C_ascend.npu_rms_norm_dynamic_quant(x.npu(), gamma.npu(), epsilon=epsilon)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=1)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=1e-6, atol=0)
