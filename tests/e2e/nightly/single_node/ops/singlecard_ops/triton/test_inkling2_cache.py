# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.inkling2_short_conv import paged_short_conv


@pytest.mark.parametrize("head_major", [False, True])
def test_native_paged_kv_replay(head_major):
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.device.device_op import DeviceOperator

    if not is_950():
        pytest.skip("Requires Ascend A5")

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
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows,dynamic,width", [(1, False, 128), (16, True, 128), (17, False, 288), (2048, True, 128)])
def test_paged_short_conv(rows, dynamic, width):
    if not get_current_hardware_profile().supports(HardwareCapability.INKLING2_PAGED_SHORT_CONV):
        pytest.skip("Requires Ascend A5")
    torch.manual_seed(42)
    heads, taps, page_size = 8, 4, 128
    channels = heads * width

    def rand(*size):
        return torch.randn(*size, dtype=torch.bfloat16)

    # Start on the last row of a page. Longer batches also include a new
    # request and a padded row with no corresponding slot in the input.
    lengths = [1] if rows == 1 else [5, rows - 6]
    blocks = torch.randperm(2 * (rows // page_size + 2), dtype=torch.int32).view(2, -1)
    cache = rand(blocks.numel(), heads, page_size, 2 * width)
    expected = cache.clone()
    x = rand(rows, channels)
    weight = rand(taps, channels) if dynamic else rand(channels, taps)
    delta = rand(rows, heads, taps) if dynamic else None
    seq = torch.full((rows,), -1, dtype=torch.int32)
    starts = torch.zeros_like(seq)
    pos = torch.zeros(rows, dtype=torch.long)
    slots = torch.empty(sum(lengths), dtype=torch.int32)
    result = x.float()
    start = 0
    for req, length in enumerate(lengths):
        offset = 127 if req == 0 else 0
        span = slice(start, start + length)
        seq[span] = req
        starts[span] = start
        pos[span] = torch.arange(offset, offset + length)
        slots[span] = blocks[req, pos[span] // page_size] * page_size + pos[span] % page_size
        prefix = x.new_zeros(taps - 1, channels)
        if offset:
            prefix = cache[blocks[req, 0], :, offset - taps + 1 : offset, width:].transpose(0, 1).flatten(1)
        history = torch.cat((prefix, x[span])).float()
        for i in range(taps):
            if dynamic:
                tap = weight[i].float() + delta[span, :, i].float().repeat_interleave(width, -1)
                result[span] += history[taps - 1 - i : taps - 1 - i + length] * tap
            else:
                result[span] += history[i : i + length] * weight[:, i].float()
        start += length

    if rows > 1:
        slots[1] = -1  # Evicted input still contributes to later rows in this step.
    active = slots >= 0
    valid = slots[active]
    expected[valid // page_size, :, valid % page_size, width:] = x[:start][active].reshape(-1, heads, width)
    result = (result * (taps * (2 if dynamic else 1) + 1) ** -0.5).bfloat16()
    target = cache.npu()
    out = torch.empty_like(x, device="npu")
    paged_short_conv(
        x.npu(),
        weight.npu(),
        target,
        pos.npu(),
        blocks.npu(),
        seq.npu(),
        slots.npu(),
        starts.npu(),
        width,
        width,
        out,
        None if delta is None else delta.flatten(1).npu(),
    )
    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(out[:start].cpu(), result[:start], rtol=0, atol=0)
