# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import math

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.inkling2_short_conv import paged_short_conv


@pytest.mark.parametrize("head_major", [False, True])
def test_native_paged_kv_replay(head_major):
    if not is_950():
        pytest.skip("Requires Ascend A5")
    from vllm_ascend.device.device_op import DeviceOperator

    page_size, heads, width = 128, 8, 128
    shape = (heads, page_size, width) if head_major else (page_size, heads, width)
    backing = torch.full((4, 2, *shape), 0.25, device="npu", dtype=torch.bfloat16)
    key_cache, value_cache = backing.unbind(1)
    keys = torch.ones((3, heads, width), device="npu", dtype=backing.dtype)
    values = -keys
    slots = torch.tensor([129, -1, 388], device="npu")

    def write():
        DeviceOperator.reshape_and_cache(keys, values, key_cache, value_cache, slots, use_bnsd=head_major)

    write()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write()

    for destinations in ([511, 126, -1], [-1, 260, 139]):
        backing.fill_(0.25)
        slots.copy_(torch.tensor(destinations, device="npu"))
        keys.neg_()
        values.neg_()
        graph.replay()
        expected = torch.full(backing.shape, 0.25, dtype=backing.dtype)
        for row, slot in enumerate(destinations):
            if slot >= 0:
                page, offset = divmod(slot, page_size)
                dest = expected[page, :, :, offset] if head_major else expected[page, :, offset]
                dest.copy_(torch.stack((keys[row], values[row])).cpu())
        assert torch.equal(backing.cpu().view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows,dynamic", [(1, False), (16, True), (16, False)])
def test_paged_short_conv(rows, dynamic):
    if not is_950():
        pytest.skip("Requires Ascend A5")
    torch.manual_seed(42)
    heads, width, taps = 2, 128, 4
    channels = heads * width

    def rand(*size):
        return torch.randn(*size, dtype=torch.bfloat16)

    cache = rand(2, heads, 128, 2 * width)
    x = rand(rows, channels)
    weight = rand(taps, channels) if dynamic else rand(channels, taps)
    delta = rand(rows, heads, taps) if dynamic else None
    # Start on the final row of page 1. The next row belongs to page 0.
    pos = torch.arange(127, 127 + rows)
    slots = (pos + 128) % 256
    seq = torch.zeros(rows, dtype=torch.int32)
    if rows > 1:
        seq[-1] = -1
        slots = slots[:-1]  # Padding has no slot in the input buffer.
    expected = cache.clone()
    history = torch.cat((cache[1, :, 124:127, width:].transpose(0, 1).flatten(1), x)).float()
    result = x.float()
    for i in range(taps):
        if dynamic:
            tap = weight[i].float() + delta[:, :, i].float().repeat_interleave(width, -1)
            result += history[taps - 1 - i : taps - 1 - i + rows] * tap
        else:
            result += history[i : i + rows] * weight[:, i].float()
    expected[slots // 128, :, slots % 128, width:] = x[: len(slots)].reshape(-1, heads, width)
    result = (result / math.sqrt(taps * (2 if dynamic else 1) + 1)).bfloat16()
    target = cache.npu()
    out = torch.empty_like(x, device="npu")
    paged_short_conv(
        x.npu(),
        weight.npu(),
        target,
        pos.npu(),
        torch.tensor([[1, 0]], dtype=torch.int32, device="npu"),
        seq.npu(),
        slots.npu(),
        torch.zeros_like(seq, device="npu"),
        width,
        width,
        out,
        None if delta is None else delta.flatten(1).npu(),
    )
    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(out[: len(slots)].cpu(), result[: len(slots)], rtol=0, atol=0)
