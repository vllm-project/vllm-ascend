# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import local_visible_lengths
from vllm_ascend.ops.triton.msa.remap_index_slots import prepare_index_decode, remap_index_slots


@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@pytest.mark.parametrize(
    "num_slots,source_dtype,output_dtype,base",
    [
        (0, torch.int64, torch.int64, 0),
        (1, torch.int32, torch.int32, 0),
        (48, torch.int64, torch.int64, 0),  # Six requests with DSpark 7.
        (255, torch.int32, torch.int64, (1 << 31) - 3 * 4 * 128),
        (256, torch.int64, torch.int32, 1 << 30),
        (257, torch.int64, torch.int64, 1 << 40),
        (2051, torch.int64, torch.int64, 0),  # Chunked Prefill with a tail.
    ],
)
def test_remap_index_slots_and_replay(shards, rank, num_slots, source_dtype, output_dtype, base):
    page_size = 128
    global_slots = torch.arange(3 * shards * page_size, device="cpu").view(3, shards, page_size) + base
    # Enumerate this rank's tokens instead of repeating the kernel's page formula.
    owned_slots = global_slots[:, rank].flatten()
    values = (torch.arange(num_slots, device="cpu") * 131) % global_slots.numel() + base
    boundaries = torch.tensor([0, -1, -129, 127, 128, 129, 255, 256, 511, 512, global_slots.numel() - 1], device="cpu")
    boundaries = torch.where(boundaries >= 0, boundaries + base, boundaries)
    count = min(num_slots, boundaries.numel())
    values[:count] = boundaries[:count]
    values = values.to(source_dtype)
    source = values.npu()
    storage = torch.full((num_slots + 2,), -123, dtype=output_dtype, device="npu")
    output = storage[1:-1]
    addresses = source.data_ptr(), output.data_ptr()
    graph = torch.npu.NPUGraph()
    for step, current_values in enumerate((values, torch.full_like(values, -1), values.roll(1))):
        source.copy_(current_values)
        output.fill_(-123)
        if step == 0:
            assert remap_index_slots(source, output, shards, rank) is output
        elif num_slots:
            if step == 1:
                with torch.npu.graph(graph):
                    remap_index_slots(source, output, shards, rank)
            graph.replay()
        expected = torch.searchsorted(owned_slots, current_values.to(torch.int64)) + base // shards
        expected = torch.where(torch.isin(current_values.to(torch.int64), owned_slots), expected, -1).to(output_dtype)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(source.cpu(), current_values, rtol=0, atol=0)
        assert (source.data_ptr(), output.data_ptr()) == addresses
        assert storage[0].item() == storage[-1].item() == -123


def _check_index_decode(slots, lengths, output, context, local, limits, shards, rank, query_len, local_blocks):
    # Count preceding tokens on the owner using CPU int64, independently of the Triton slot helper.
    owned = (slots >= 0) & (slots // 128 % shards == rank)
    expected = torch.where(owned, local_visible_lengths(slots, shards, rank, 128), -1)
    scored = (lengths - 1).clamp_min(0) // 128 * 128 if local_blocks else lengths
    visible = lengths[:, None] - torch.arange(query_len - 1, -1, -1, dtype=torch.int32)
    pages = ((visible + 127) // 128 - local_blocks).clamp_min(0)
    active = pages.numel()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(context.cpu(), lengths - query_len, rtol=0, atol=0)
    torch.testing.assert_close(local.cpu(), local_visible_lengths(scored, shards, rank, 128), rtol=0, atol=0)
    expected_limits = local_visible_lengths(pages.flatten(), shards, rank, 1)
    torch.testing.assert_close(limits[:active].cpu(), expected_limits, rtol=0, atol=0)
    assert not limits[active:].cpu().any()


@pytest.mark.parametrize("source_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shards,rank,query_len,local_blocks", [(2, 0, 1, 0), (4, 2, 8, 1)])
def test_prepare_index_decode(shards, rank, query_len, local_blocks, source_dtype):
    seq_lens = torch.tensor([0, 127, 128, 129, 257, 513, 1028, 4096, 131072], dtype=torch.int32).repeat(4)
    limits = torch.empty(8192, dtype=torch.int32, device="npu")
    # Shrink from 288 to 120 speculative rows with whole inactive tiles.
    for lengths, extra in ((seq_lens, 0), (seq_lens[:15], 257), (seq_lens[:15], 0)):
        active = lengths.numel() * query_len
        slots = torch.arange(active + extra) * 131 - 1
        # Include the last representable slot on every shard and a negative sentinel.
        slots[1 : 1 + shards] = torch.iinfo(source_dtype).max - 128 * torch.arange(shards)
        slots[1 + shards] = torch.iinfo(source_dtype).min
        if not extra:
            slots = torch.nn.functional.pad(slots, (0, 1024 - active), value=-1)
        source = slots.to(source_dtype).npu()
        output = torch.full_like(source, -2, dtype=torch.int64)
        context = torch.empty_like(lengths, device="npu")
        local = torch.empty_like(context)
        limits.fill_(-1)
        prepare_index_decode(
            source, output, lengths.npu(), context, local, limits, shards, rank, query_len, local_blocks
        )

        _check_index_decode(slots, lengths, output, context, local, limits, shards, rank, query_len, local_blocks)
        assert torch.equal(source.cpu(), slots)


@pytest.mark.parametrize("rank", range(4))
def test_prepare_index_decode_replay(rank):
    # Four requests with seven drafts each, crossing physical page boundaries.
    shards, query_len, local_blocks = 4, 8, 1
    source = torch.empty(32, dtype=torch.int32, device="npu")
    output = torch.empty_like(source, dtype=torch.int64)
    seq_lens = torch.empty(4, dtype=torch.int32, device="npu")
    context = torch.empty_like(seq_lens)
    local = torch.empty_like(seq_lens)
    limits = torch.empty(8192, dtype=torch.int32, device="npu")
    args = source, output, seq_lens, context, local, limits, shards, rank, query_len, local_blocks
    graph = torch.npu.NPUGraph()
    for step in range(3):
        slots = ((torch.arange(4)[:, None] + step) * 128 + torch.arange(124, 132)).flatten()
        slots[step] = -1
        lengths = torch.tensor([128, 256, 384, 131072], dtype=torch.int32) + step
        source.copy_(slots.to(torch.int32))
        seq_lens.copy_(lengths)
        for buffer in (output, context, local, limits):
            buffer.fill_(-2)
        if step == 0:
            prepare_index_decode(*args)
        else:
            if step == 1:
                with torch.npu.graph(graph):
                    prepare_index_decode(*args)
            graph.replay()
        _check_index_decode(slots, lengths, output, context, local, limits, shards, rank, query_len, local_blocks)
        assert torch.equal(source.cpu(), slots)
        assert torch.equal(seq_lens.cpu(), lengths)
