# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer
from vllm_ascend.ops.triton.engram_lookup import try_gather_flash_engram_int8_rows


@pytest.mark.parametrize(
    ("tokens", "width", "group", "repeated", "vocab_start", "head_stride"),
    [
        (8192, 96, 16, True, 0, 1),
        (2048, 96, 16, False, 0, 1),
        (2176, 40, 5, True, 2**31 + 13, 2),
        (137, 120, 12, False, 23, 2),
    ],
)
def test_hy4_mapped_int8_engram(tokens, width, group, repeated, vocab_start, head_stride):
    if not is_950():
        pytest.skip("HY4 mapped Prefill lookup requires Ascend A5")

    device = torch.device("npu", torch.npu.current_device())
    rows, heads = 8192, 16
    head_start, head_end = 1, heads + 1
    vocab_end = vocab_start + rows
    generator = torch.Generator().manual_seed(42)
    codes = torch.randint(-128, 128, (rows, width), dtype=torch.int8, generator=generator)
    scales = torch.rand((rows, width // group), generator=generator) + 0.125
    dtype = torch.int64 if vocab_start >= 2**31 else torch.int32
    sample_count = 17 if repeated else tokens
    ids = torch.randint(vocab_start, vocab_end, (sample_count, heads + 2), dtype=dtype, generator=generator)
    if repeated:
        ids[:, head_end - 1] = torch.arange(vocab_start, vocab_start + sample_count, dtype=dtype)
    else:
        # The planner must compare every local head when one hash collides.
        ids[:, head_end - 1] = vocab_start + 2
    ids[::4, head_start] = -1
    ids[1::4, head_start + 1] = vocab_end
    ids[2::4, head_start + 2] = vocab_start - 1
    ids = ids.repeat(((tokens + sample_count - 1) // sample_count, 1))[:tokens]
    padded = torch.empty((tokens, ids.size(1) * head_stride), dtype=dtype)
    padded[:, ::head_stride] = ids
    hashes = padded.to(device)[:, ::head_stride]

    selected = ids[:, head_start:head_end].long()
    local = (selected - vocab_start).clamp(0, rows - 1)
    expected = (codes[local].float().unflatten(-1, (width // group, group)) * scales[local].unsqueeze(-1)).flatten(-2)
    expected.masked_fill_(~((selected >= vocab_start) & (selected < vocab_end)).unsqueeze(-1), 0)

    owner = torch.nn.Module()
    with ExitStack() as stack:
        weight = HostUvaBuffer(codes.shape, codes.dtype, device, "test_weight", owner)
        stack.callback(weight.close)
        scale = HostUvaBuffer(scales.shape, scales.dtype, device, "test_scale", owner)
        stack.callback(scale.close)
        weight.tensor.copy_(codes)
        scale.tensor.copy_(scales)
        actual = try_gather_flash_engram_int8_rows(
            hashes,
            weight.ptrs,
            scale.ptrs,
            head_start,
            head_end,
            vocab_start,
            vocab_end,
            codes=weight.tensor,
            scales=scale.tensor,
        )
        assert actual is not None
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
