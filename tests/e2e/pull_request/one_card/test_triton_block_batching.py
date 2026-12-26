# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise worker registration and ordinary kernel reuse on Ascend A2."""

import pytest
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import adapt_patch


@triton.jit
def _copy_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(y_ptr + offsets, tl.load(x_ptr + offsets))


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="A2 worker policy")
def test_auto_reuses_ordinary_kernel():
    pytest.importorskip("triton.backends.ascend.block_batching")
    adapt_patch()
    x = torch.arange(256 * 512, dtype=torch.float32, device="npu")
    y = torch.empty_like(x)
    ordinary = _copy_kernel[(256,)](x, y, BLOCK_SIZE=512)
    torch.testing.assert_close(y, x, rtol=0, atol=0)
    assert ordinary.metadata.block_batching_factor == 1
    assert not hasattr(ordinary, "block_auto_selection")
    assert not hasattr(ordinary, "candidate")

    y.zero_()
    automatic = _copy_kernel[(256,)](x, y, BLOCK_SIZE=512, block_batching_factor="auto")
    assert automatic is ordinary
    torch.testing.assert_close(y, x, rtol=0, atol=0)
