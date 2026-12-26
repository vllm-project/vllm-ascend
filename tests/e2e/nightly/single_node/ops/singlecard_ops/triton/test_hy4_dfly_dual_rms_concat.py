# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.hy4_dfly_test_utils import (
    assert_float_close,
    norm_inputs,
    rms_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@torch.inference_mode()
def test_dual_rms_concat_preserves_rounding_and_inputs():
    batch = 32
    dtype = torch.bfloat16
    strided = True
    hidden, residual, weight, _ = norm_inputs(batch, dtype, strided)
    h, r, w = (t.cpu() for t in (hidden, residual, weight))
    other_rms = r.float() * torch.rsqrt(r.float().square().mean(-1, keepdim=True) + 1e-3)
    expected = torch.cat((rms_reference(h, w), (other_rms * w.float()).to(w.dtype)), -1)
    actual = fused_eh_norm(None, hidden, residual, weight, weight, 1e-6, hidden_eps=1e-3, enable_fp_fusion=False)
    assert_float_close(actual, expected)
    for actual, original in zip((hidden, residual, weight), (h, r, w)):
        torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)
