# SPDX-License-Identifier: Apache-2.0
"""Bounded collectives must cover each logical KV exactly once."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.context_parallel import kv_chunk_utils as chunks


@pytest.mark.parametrize("lengths", [[0, 1, 7, 30, 0, 51], [256] * 7, [17] * 65])
@pytest.mark.parametrize("split_to_fill", [False, True])
def test_context_plan_covers_histories_and_charges_padding(lengths, split_to_fill):
    covered = [0] * len(lengths)
    for plan in chunks.plan_context_chunks(lengths, 64, 8, split_to_fill=split_to_fill):
        assert sum((n + 7) // 8 * 8 for n in plan.seq_lens) <= 64
        for request, start, length in zip(range(plan.request_start, plan.request_end), plan.starts, plan.seq_lens):
            assert start == covered[request]
            if not split_to_fill and lengths[request] <= 64:
                assert start == 0 and length == lengths[request]
            covered[request] += length
    assert covered == lengths


@pytest.mark.parametrize("world,interleave", [(2, 4), (3, 12), (4, 128), (2, 768)])
@pytest.mark.parametrize("local_requests", [(2, 0, 2, 1), ()])
@pytest.mark.parametrize("components", [1, 2])
def test_chunk_gather_restores_only_current_context(monkeypatch, world, interleave, local_requests, components):
    block_size = 128
    lengths = [777, 3, 8197]
    owned = [[[p for p in range(n) if p // interleave % world == rank] for n in lengths] for rank in range(world)]
    counts = [(max(len(owned[r][i]) for r in range(world)) + block_size - 1) // block_size for i in range(len(lengths))]
    ids = torch.randperm(sum(counts), generator=torch.Generator().manual_seed(11)) + 1
    table = torch.full((len(lengths), max(counts) + 7), -1, dtype=torch.int32)
    offset = 0
    for request, count in enumerate(counts):
        table[request, :count] = ids[offset : offset + count]
        offset += count
    caches = []
    for rank in range(world):
        rank_caches = [torch.full((2 * (sum(counts) + 1), block_size, 1, 1), -99.0)[::2] for _ in range(components)]
        for request in range(len(lengths)):
            for local, position in enumerate(owned[rank][request]):
                for component, cache in enumerate(rank_caches):
                    cache[table[request, local // block_size], local % block_size, 0, 0] = (
                        component * 100000 + request * 10000 + position
                    )
        caches.append(tuple(rank_caches))
    # Permuted process-group order exercises PCP-first logical ranks.
    order = torch.arange(world - 1, -1, -1)
    row_bytes = chunks.kv_cache_row_bytes(caches[0])
    budget = max(8, 2 * interleave // block_size) * (world + 1) * row_bytes
    monkeypatch.setattr(chunks, "KV_CHUNK_WORKSPACE_BYTES", budget)
    workspace = torch.empty(budget, dtype=torch.uint8)
    monkeypatch.setattr(chunks, "kv_chunk_workspace", lambda: workspace)
    plan = chunks.DCPKVPlan(
        table,
        lengths,
        list(local_requests),
        torch.tensor([lengths[i] for i in local_requests]),
        world,
        interleave,
        block_size,
        order,
        torch.tensor(counts),
        list(range(len(local_requests) + 1)),
    )
    parts = plan.chunks(row_bytes)
    assert len(parts) > 1
    assert plan.chunks(row_bytes) is parts
    covered = [0] * len(local_requests)
    for part in parts:
        assert part.block_ids.numel() * row_bytes * (world + 1) <= budget
        active = part.lengths.nonzero().flatten().tolist()
        assert (part.query_start, part.query_end) == ((min(active), max(active) + 1) if active else (0, 0))

        def gather(send, group, output, async_op, part=part):
            payloads = []
            for rank in order.argsort().tolist():
                payloads.append(
                    torch.cat(
                        [
                            cache[part.block_ids].contiguous().view(torch.uint8).reshape(part.block_ids.numel(), -1)
                            for cache in caches[rank]
                        ],
                        dim=1,
                    )
                )
            torch.testing.assert_close(send, payloads[order[0]])
            output.copy_(torch.cat(payloads))
            return output, None

        monkeypatch.setattr(chunks, "all_gather_async", gather)
        gathered = chunks.gather_kv_chunk(caches[0], part, SimpleNamespace(world_size=world))
        for row, request in enumerate(local_requests):
            length = int(part.lengths[row])
            if length == 0:
                continue
            assert int(part.starts[row]) == covered[row]
            positions = torch.arange(length)
            pages = part.block_table[row, positions // block_size].long()
            for component, cache in enumerate(gathered):
                actual = cache[pages, positions % block_size, 0, 0]
                expected = component * 100000 + request * 10000 + positions + covered[row]
                torch.testing.assert_close(actual, expected.float())
            covered[row] += length
    assert covered == [lengths[i] for i in local_requests]


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.bfloat16])
def test_gather_preserves_raw_bits_in_strided_pages(monkeypatch, dtype):
    raw = torch.arange(256, dtype=torch.uint8).view(8, 4, 1, 8)[::2]
    cache = raw.view(dtype)
    ids = torch.tensor([3, 0, 3])
    workspace = torch.empty(4096, dtype=torch.uint8)
    monkeypatch.setattr(chunks, "kv_chunk_workspace", lambda: workspace)

    def gather(send, group, output, async_op):
        output.copy_(send.repeat(group.world_size, 1))
        return output, None

    monkeypatch.setattr(chunks, "all_gather_async", gather)
    (actual,), _ = chunks.gather_kv_rows((cache,), ids, SimpleNamespace(world_size=2))
    torch.testing.assert_close(actual.view(torch.uint8), raw[ids].repeat(2, 1, 1, 1), atol=0, rtol=0)
