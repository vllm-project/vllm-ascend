# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.hy4_dfly_test_utils import (
    NORM_CASES,
    assert_float_close,
    norm_inputs,
    rms_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.dual_rms_concat import dual_rms_concat

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch,dtype,strided", NORM_CASES)
@torch.inference_mode()
def test_dual_rms_concat_preserves_rounding_and_inputs(batch, dtype, strided):
    hidden, residual, weight, _ = norm_inputs(batch, dtype, strided)
    h, r, w = (t.cpu() for t in (hidden, residual, weight))
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    other = SimpleNamespace(weight=weight, variance_epsilon=1e-3)
    other_rms = r.float() * torch.rsqrt(r.float().square().mean(-1, keepdim=True) + other.variance_epsilon)
    expected = torch.cat((rms_reference(h, w), (other_rms * w.float()).to(w.dtype)), -1)
    assert_float_close(dual_rms_concat(hidden, residual, norm, other), expected)
    for actual, original in zip((hidden, residual, weight), (h, r, w)):
        torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)
