# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from unittest.mock import Mock

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.inkling2_mini.eager import short_conv
from vllm_ascend.ops.triton.inkling2_short_conv import make_short_conv


@pytest.mark.parametrize(
    ("rows", "dynamic", "strided"),
    [
        (1, False, False),
        (16, True, False),
        (17, False, False),
        (32, True, False),
        (2048, False, False),
        (2049, False, False),
        (8, False, True),
    ],
)
def test_short_conv(rows, dynamic, strided):
    if not is_950():
        pytest.skip("Inkling 2 Mini is validated on Ascend A5.")

    torch.manual_seed(42)
    device = torch.device("npu", torch.npu.current_device())
    heads, width, taps, page = 4, 128, 4, 128
    channels = heads * width

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16).to(device)

    x = rand(rows, channels * 2)[:, ::2] if strided else rand(rows, channels)
    weight = rand(taps, channels) if dynamic else rand(channels, taps)
    delta = rand(rows, heads * taps) if dynamic else None
    positions = torch.arange(page - 1, page - 1 + rows, device=device)
    pages = (page - 2 + rows) // page + 1
    blocks = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache = rand(pages, heads, page, width * 2)
    reference_cache = cache.clone()
    zeros = torch.zeros(rows, dtype=torch.int32, device=device)
    args = (positions, blocks, zeros, positions, zeros, width, width, rand(rows, channels), rand(rows, channels))
    expected = short_conv(x, weight, reference_cache, *args, dynamic=delta)
    fallback = Mock(wraps=short_conv)
    actual = make_short_conv(fallback)(x, weight, cache, *args, dynamic=delta)
    assert fallback.called == (rows > 2048 or strided)
    assert torch.equal(actual, expected)
    assert torch.equal(cache, reference_cache)
