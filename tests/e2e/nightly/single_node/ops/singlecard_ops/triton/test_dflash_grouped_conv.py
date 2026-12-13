# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.spec_decode.dflash_grouped_conv import dflash_two_tap_conv


@pytest.mark.parametrize("rows,hidden", [(8, 4096), (16, 7168), (8, 8192)])
def test_two_tap_conv_matches_dflash(rows, hidden):
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("A3 draft convolution")
    x = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
    delta = torch.randn(rows, 2, 2, hidden // 16, device=x.device, dtype=x.dtype)
    base = torch.randn(2, 2, hidden, device=x.device, dtype=x.dtype)
    if rows > 8:
        # A new request must never read the previous request's last token.
        x[7].fill_(float("nan"))
    for side in (0, 1):
        expected = dflash2_grouped_conv(x, delta[:, side], base[side], 8, 16)
        actual = dflash_two_tap_conv(x, delta[:, side], base[side], 8)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        if rows > 8:
            assert torch.isfinite(actual[8]).all()
