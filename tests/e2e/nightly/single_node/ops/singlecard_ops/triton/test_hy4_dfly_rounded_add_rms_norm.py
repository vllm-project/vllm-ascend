# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.hy4_dfly_test_utils import (
    assert_float_close,
    norm_inputs,
    rms_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.rounded_add_rms_norm import rounded_add_rms_norm

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@torch.inference_mode()
def test_add_rms_preserves_rounding_and_inputs():
    batch = 32
    dtype = torch.bfloat16
    strided = True
    hidden, residual, weight, _ = norm_inputs(batch, dtype, strided)
    h, r, w = (t.cpu() for t in (hidden, residual, weight))
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    expected_residual = (h.float() + r.float()).to(h.dtype)
    normalized, updated = rounded_add_rms_norm(hidden, residual, norm)
    dense_normalized, dense_updated = rounded_add_rms_norm(hidden.contiguous(), residual.contiguous(), norm)
    # A layout-dependent reduction can change BF16 rounding even if it passes
    # reference tolerances. Both layouts must retain the same HY4 arithmetic.
    torch.testing.assert_close(dense_normalized, normalized, rtol=0, atol=0)
    torch.testing.assert_close(dense_updated, updated, rtol=0, atol=0)
    torch.testing.assert_close(updated.cpu(), expected_residual, rtol=0, atol=0)
    assert_float_close(normalized, rms_reference(expected_residual, w))
    for actual, original in zip((hidden, residual, weight), (h, r, w)):
        torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)
