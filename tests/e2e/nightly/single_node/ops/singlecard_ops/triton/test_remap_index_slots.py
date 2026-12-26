# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import local_visible_lengths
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


@pytest.mark.parametrize("shards,rank,query_len,local_blocks", [(2, 0, 1, 0), (4, 2, 8, 1)])
def test_prepare_index_decode(shards, rank, query_len, local_blocks):
    seq_lens = torch.tensor([0, 127, 128, 129, 257, 513, 1028, 4096, 131072], dtype=torch.int32).repeat(4)
    limits = torch.empty(8192, dtype=torch.int32, device="npu")
    # Shrink from 288 to 120 speculative rows with whole inactive tiles.
    for lengths, extra in ((seq_lens, 0), (seq_lens[:15], 257), (seq_lens[:15], 0)):
        active = lengths.numel() * query_len
        slots = torch.arange(active + extra) * 131 - 1
        if not extra:
            slots = torch.nn.functional.pad(slots, (0, 1024 - active), value=-1)
        slots = slots.npu()
        output = torch.full_like(slots, -2)
        context = torch.empty_like(lengths, device="npu")
        local = torch.empty_like(context)
        limits.fill_(-1)
        prepare_index_decode(
            slots, output, lengths.npu(), context, local, limits, shards, rank, query_len, local_blocks
        )

        scored = (lengths - 1).clamp_min(0) // 128 * 128 if local_blocks else lengths
        visible = lengths[:, None] - torch.arange(query_len - 1, -1, -1)
        pages = ((visible + 127) // 128 - local_blocks).clamp_min(0)
        assert torch.equal(output, remap_index_slots(slots, torch.empty_like(slots), shards, rank))
        assert torch.equal(context.cpu(), lengths - query_len)
        assert torch.equal(local.cpu(), local_visible_lengths(scored, shards, rank, 128))
        assert torch.equal(limits[:active].cpu(), local_visible_lengths(pages.flatten(), shards, rank, 1))
        assert not limits[active:].cpu().any()
