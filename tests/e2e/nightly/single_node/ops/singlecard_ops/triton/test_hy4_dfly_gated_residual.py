# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.hy4_dfly_test_utils import NORM_CASES, norm_inputs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.gated_residual import gated_residual

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch,dtype,strided", NORM_CASES)
@torch.inference_mode()
def test_gated_residual_preserves_rounding_and_inputs(batch, dtype, strided):
    hidden, residual, _, gate = norm_inputs(batch, dtype, strided)
    h, r, g = (t.cpu() for t in (hidden, residual, gate))
    expected = (h.float() + (r.float() * g.float()).to(dtype).float()).to(dtype)
    torch.testing.assert_close(gated_residual(hidden, residual, gate).cpu(), expected, rtol=0, atol=0)
    for actual, original in zip((hidden, residual, gate), (h, r, g)):
        torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)
