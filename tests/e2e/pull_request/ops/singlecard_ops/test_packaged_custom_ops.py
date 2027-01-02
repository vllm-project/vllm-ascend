# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys

import pytest

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires the A2/A3 packaged AddRmsNormBias operator",
)
def test_direct_import_without_custom_opp_path():
    # The test runner may already have registered custom ops. A fresh child
    # must be able to execute the kernel, not just resolve the ACLNN symbols.
    env = os.environ.copy()
    env.pop("ASCEND_CUSTOM_OPP_PATH", None)
    script = """
import os

import torch
import torch_npu

assert "ASCEND_CUSTOM_OPP_PATH" not in os.environ
import vllm_ascend.vllm_ascend_C

x = torch.ones(1, 128, device="npu")
gamma = torch.ones(128, device="npu")
y, rstd, residual = torch.ops._C_ascend.npu_add_rms_norm_bias(x, x, gamma, gamma, 1e-6)
torch.testing.assert_close(y.cpu(), torch.full((1, 128), 2.0))
torch.testing.assert_close(rstd.cpu(), torch.full((1, 1), 0.5))
torch.testing.assert_close(residual.cpu(), torch.full((1, 128), 2.0))
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=180)
