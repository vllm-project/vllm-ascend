# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.attention.dsa_v41 import build_replay_swa_slots, gather_replay_swa_cache


def _case(device, block_size, strided=False):
    cache = torch.randn((9, block_size, 1, 512), device=device, dtype=torch.bfloat16)
    if strided:
        cache = cache[::2]
    table = torch.tensor([[3, 0, 1, 2], [2, 4, 3, 0], [0, 0, 0, 0]], dtype=torch.int32, device=device)
    starts = torch.tensor([block_size - 1, block_size + 1, 0], dtype=torch.int32, device=device)
    lengths = torch.tensor([2 * block_size + 3, block_size + 2, 0], dtype=torch.int32, device=device)
    return cache, table, starts, lengths


def _check(cache, table, starts, lengths, output):
    block_size = cache.shape[1]
    rows = [
        [max(0, min(start + row, length - 1)) for row in range(2 * block_size)]
        for start, length in zip(starts.cpu().tolist(), lengths.cpu().tolist())
    ]
    positions = torch.tensor(rows)
    blocks = table.cpu().gather(1, positions // block_size)
    expected = cache.cpu()[blocks, positions % block_size].reshape(-1, block_size, 1, 512)
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(("block_size", "strided_cache"), [(32, False), (64, False), (128, False), (128, True)])
def test_replay_swa_gather(block_size, strided_cache):
    cache, table, starts, lengths = _case("npu", block_size, strided_cache)
    table = table.repeat_interleave(2, dim=1)[:, ::2] if strided_cache else table
    slots = build_replay_swa_slots(table, starts, lengths, block_size, 2)
    assert slots.dtype == torch.int64
    _check(cache, table, starts, lengths, gather_replay_swa_cache(cache, slots))


def test_replay_swa_gather_empty():
    cache, table, starts, lengths = _case("npu", 128)
    slots = build_replay_swa_slots(table[:0], starts[:0], lengths[:0], 128, 2)
    assert gather_replay_swa_cache(cache, slots).shape == (0, 128, 1, 512)


def test_replay_swa_gather_aclgraph_updates_cache_and_metadata():
    cache, table, starts, lengths = _case("npu", 128)

    def run():
        return gather_replay_swa_cache(cache, build_replay_swa_slots(table, starts, lengths, 128, 2))

    _check(cache, table, starts, lengths, run())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()
    table[0, 1] = 4
    starts[1] = 0
    lengths[1] += 128
    cache[4].fill_(17)
    graph.replay()
    _check(cache, table, starts, lengths, output)
