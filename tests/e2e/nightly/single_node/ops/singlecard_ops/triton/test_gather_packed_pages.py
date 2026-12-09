# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.gather_packed_pages import gather_packed_pages


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="A5 packed cache")
@pytest.mark.parametrize(("rows", "cols"), [(128, 544), (64, 320), (64, 64), (64, 4), (8, 544)])
def test_gather_strided_packed_planes(rows, cols):
    backing = torch.randint(256, (8, rows + 1, 1, cols + 32), dtype=torch.uint8)
    # A layer or an index scale plane can start inside a larger allocation.
    cache = backing.npu()[:, :rows, :, 16 : 16 + cols]
    pages = torch.tensor([6, 1, 6, 0, 4])
    actual = gather_packed_pages(cache, pages.npu())
    expected = backing[:, :rows, :, 16 : 16 + cols].index_select(0, pages)
    assert torch.equal(actual.cpu(), expected)
    assert actual.is_contiguous()
