# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from datetime import timedelta
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import (
    merge_topk_candidates,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.minimax_m3.msa_m3 import AscendMiniMaxM3IndexerMetadataBuilder
from vllm_ascend.models.minimax_m3.ops import msa_m3_npu
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import index_decode_topk_fused
from vllm_ascend.ops.triton.msa.msa_m3_index_topk import merge_index_pages
from vllm_ascend.ops.triton.msa.remap_index_slots import remap_index_slots
from vllm_ascend.ops.triton.sharded_indexer import build_local_key_lengths, pack_local_candidates


@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@pytest.mark.parametrize("pages_per_rank", [1, 2])
def test_indexer_dcp_group_slots_on_graph_replay(shards, rank, pages_per_rank):
    from vllm_ascend.models.minimax_m3.minimax_m3 import _scatter_index_cache
    from vllm_ascend.worker.v2.block_table import AscendBlockTables

    page = 128
    # A scheduled request has contiguous query positions. Span two slot-kernel
    # tiles and a partial third tile, including every TP2/TP4 owner.
    positions = torch.arange(2051)
    n = len(positions)
    logical_block_size = page * shards
    block_count = (n + logical_block_size - 1) // logical_block_size
    spans, widths = [logical_block_size], [block_count]
    main_ids = list(range(block_count, 0, -1))
    groups = [main_ids]
    if pages_per_rank > 1:
        spans.append(logical_block_size * pages_per_rank)
        widths.append((n + spans[-1] - 1) // spans[-1])
        groups.append(list(range(block_count + 1, block_count + 1 + widths[-1])))
    tables = AscendBlockTables(spans, 1, n + 2, widths, torch.device("npu"))
    req = torch.tensor([0], dtype=torch.int32, device="npu")
    qsl = torch.tensor([0, n], dtype=torch.int32, device="npu")
    pos = positions.npu()
    values = torch.arange(n * page).remainder(251).view(n, page).bfloat16()
    writes = values.npu()
    cache = torch.full(((max(groups[-1]) + 1) * pages_per_rank, page, page), -5, device="npu", dtype=writes.dtype)
    local_slots = torch.empty(n + 2, device="npu", dtype=torch.int64)

    def update():
        tables.append_block_ids(0, tuple(groups), True)
        tables.apply_staged_writes()

    def forward():
        bt = tables.gather_block_tables(req, 1)
        slots = tables.compute_slot_mappings(req, qsl, pos, n + 2)
        remap_index_slots(slots[-1], local_slots, shards, rank)
        _scatter_index_cache(cache, writes, local_slots[:n])
        return bt[-1], slots[0]

    update()
    forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        manager_table, slots = forward()
    buffers = (manager_table, slots, local_slots, cache)
    ptrs = [x.data_ptr() for x in buffers]
    assert len(set(ptrs)) == len(ptrs)
    for _ in range(3):
        for ids in groups:
            ids.reverse()
        update()
        cache.fill_(-5)
        graph.replay()
        assert manager_table[0, : len(groups[-1])].tolist() == groups[-1]
        logical, offset = positions // page, positions % page
        ids = torch.tensor(main_ids)[logical // shards]
        expected_main = (ids * shards + logical % shards) * page + offset
        idx = torch.tensor(groups[-1])[positions // spans[-1]]
        local_page = idx * pages_per_rank + logical // shards % pages_per_rank
        expected_index = torch.where(logical % shards == rank, local_page * page + offset, -1)
        torch.testing.assert_close(slots[:n].cpu(), expected_main.to(torch.int32))
        torch.testing.assert_close(local_slots[:n].cpu(), expected_index)
        assert (slots[n:] == -1).all() and (local_slots[n:] == -1).all()
        expected = torch.full(cache.shape, -5, dtype=values.dtype)
        owned = expected_index >= 0
        expected.view(-1, page)[expected_index[owned]] = values[owned]
        assert torch.equal(cache.cpu(), expected)
        live_tables = tables.gather_block_tables(req, 1)
        live_slots = tables.slot_mappings
        assert [x.data_ptr() for x in (live_tables[-1], live_slots[0], local_slots, cache)] == ptrs


@pytest.mark.parametrize(
    "world, lengths, query_len, init_blocks, local_blocks",
    [
        (4, [131072 + 4] * 7, 8, 0, 1),  # A5 decode, crossing a page boundary.
        (4, [131072] * 12, 8, 0, 1),  # A3 decode.
        (4, [131072], 1, 0, 1),  # Same TP4 kernel with a single query token.
        (2, [129], 1, 0, 0),  # Partial pack tile and fewer than 16 pages.
        (2, [1, 131072], 1, 1, 1),  # Overlapping and disjoint forced pages.
    ],
)
def test_merge_index_pages(world, lengths, query_len, init_blocks, local_blocks):
    """Simulate all TP peers on one NPU and compare with dense CPU selection."""
    heads, topk, page_size = 4, 16, 128
    seq_lens = torch.tensor(lengths, dtype=torch.int32)
    tokens = len(lengths) * query_len
    offsets = torch.arange(tokens, dtype=torch.int32) % query_len
    pages = (seq_lens.repeat_interleave(query_len) - query_len + offsets + page_size) // page_size
    recent = (pages - local_blocks).clamp_min(0)
    width = max(world * topk, int(pages.max()))
    page_ids = torch.arange(width, dtype=torch.int32).expand(heads, tokens, -1)
    scores = torch.rand(heads, tokens, width, generator=torch.Generator().manual_seed(1024))
    scores[0, -1] = 1  # Cross-rank tie at the cutoff.
    # Give forced pages priority in the dense oracle. Pack must remove them
    # from the ordinary candidates and merge must restore each exactly once.
    scores.masked_fill_((page_ids < init_blocks) | (page_ids >= recent[:, None]), 2)
    scores.masked_fill_(page_ids >= pages[:, None], -torch.inf)
    winners = merge_topk_candidates(page_ids, scores, topk)
    expected = winners.masked_fill(winners < 0, width).sort(dim=-1).values
    expected.masked_fill_(expected == width, -1)

    packed = []
    for rank in range(world):
        values, columns = scores[..., rank::world].sort(dim=-1, descending=True, stable=True)
        values = values[..., :topk].contiguous()
        columns = columns[..., :topk].int().masked_fill(~values.isfinite(), -1)
        limits = (recent + world - 1 - rank) // world
        ids = columns * world + rank
        valid = (ids >= init_blocks) & (ids < recent[:, None])
        gold = torch.stack((ids.masked_fill(~valid, -1), values.masked_fill(~valid, -torch.inf).view(torch.int32)), -1)
        inputs = (columns.reshape(-1, 1, topk), values.reshape(-1, 1, topk), limits)
        cols_npu, values_npu, limits_npu = (tensor.npu() for tensor in inputs)
        pairs = pack_local_candidates(
            cols_npu, values_npu, world, rank, 1, page_limits=limits_npu, init_blocks=init_blocks
        )
        torch.testing.assert_close(pairs.cpu(), gold.reshape(-1, topk, 2), rtol=0, atol=0)
        for actual, original in zip((cols_npu, values_npu, limits_npu), inputs):
            torch.testing.assert_close(actual.cpu(), original, rtol=0, atol=0)
        packed.append(pairs)

    gathered, lengths_npu = torch.cat(packed), seq_lens.npu()
    for rank, owned in enumerate(expected.chunk(world)):
        received = torch.cat([part.chunk(world)[rank] for part in packed])
        for pairs, local_only in ((gathered, False), (received, True)):
            indices, counts = merge_index_pages(
                pairs, lengths_npu, tokens, query_len, rank, world, init_blocks, local_blocks, local_only=local_only
            )
            torch.testing.assert_close(indices.cpu(), owned, rtol=0, atol=0)
            torch.testing.assert_close(counts.cpu(), (owned >= 0).sum(-1).int(), rtol=0, atol=0)
    torch.testing.assert_close(gathered, torch.cat(packed), rtol=0, atol=0)
    torch.testing.assert_close(lengths_npu.cpu(), seq_lens, rtol=0, atol=0)


@pytest.fixture(scope="module")
def native_tp_group():
    """Keep one HCCL communicator across the native layout/replay cases."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (2, 4):
        pytest.skip("requires torchrun with TP2 or TP4")
    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("hccl", timeout=timedelta(minutes=5))
    yield world, rank
    torch.npu.synchronize()
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("pages_per_block", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int8])
@pytest.mark.parametrize("local_blocks", [1, 0])
def test_native_sharded_tp_graph_replay(monkeypatch, pages_per_block, native_tp_group, dtype, local_blocks):
    """Check CANN/HCCL against a dense oracle, including ties and live graphs."""
    world, rank = native_tp_group
    page, heads, topk, requests = 128, 4, 16, 6
    manager_width = (72 + world * pages_per_block - 1) // (world * pages_per_block)
    width = manager_width * pages_per_block

    def gather(tensor, dim):
        output = torch.empty((world * tensor.shape[0], *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        torch.distributed.all_gather_into_tensor(output, tensor.contiguous())
        return output

    group = SimpleNamespace(world_size=world, rank_in_group=rank, all_gather=gather)
    monkeypatch.setattr(msa_m3_npu, "get_tp_group", lambda: group)

    def make_state(query_len):
        seqs = torch.tensor([0, 128, 129, 3 * page - 3, 3 * page + 5, 68 * page + 5], dtype=torch.int32)
        if not local_blocks:
            seqs[-1] = topk * page + 4
        ids = torch.arange(1, requests * manager_width + 1, dtype=torch.int32).view(requests, -1).flip(-1)
        ids[0], ids[4, 0] = -1, ids[3, 0]  # Empty row and a shared prefix.
        builder = object.__new__(AscendMiniMaxM3IndexerMetadataBuilder)
        builder.index_page_offsets = torch.arange(pages_per_block, dtype=torch.int32, device="npu")
        builder.expanded_index_tables = {}
        builder.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=requests))
        builder.block_size, builder.index_page_shards, builder.index_page_rank = page, world, rank
        manager, seq = ids.npu(), seqs.npu()
        table = builder._expand_index_block_table(manager)
        gather_ids, gathered_table = builder._build_prefill_gather_metadata(table, seqs)
        physical = torch.arange((requests * manager_width + 1) * pages_per_block, device="npu")
        rebuilt = gather(physical[gather_ids] + rank * 100000, 0)[gathered_table.long()].cpu()
        for request, length in enumerate(seqs.tolist()):
            logical = torch.arange((length + page - 1) // page)
            column = logical // world
            expected = logical % world * 100000 + ids[request, column // pages_per_block] * pages_per_block
            expected += column % pages_per_block
            torch.testing.assert_close(rebuilt[request, : len(logical)], expected.to(rebuilt.dtype), rtol=0, atol=0)
            assert (gathered_table[request, len(logical) :] == 0).all()
        local_lens = torch.empty(requests, dtype=torch.int32, device="npu")
        limits = torch.empty(requests * query_len, dtype=torch.int32, device="npu")
        query = torch.zeros((requests * query_len, heads, page), dtype=torch.bfloat16, device="npu")
        cache = torch.empty(((requests * manager_width + 1) * pages_per_block, page, page), dtype=dtype, device="npu")
        scales = torch.empty((*cache.shape[:2], 1), dtype=torch.float32, device="npu") if dtype == torch.int8 else None
        starts = torch.arange(requests + 1, dtype=torch.int32, device="npu") * query_len
        start_loc = torch.zeros(requests, dtype=torch.int32, device="npu")
        signs = torch.tensor([1, -1, 2, -2], dtype=query.dtype)

        def update(step):
            current, blocks = seqs.clone(), ids.flip(-1) if step else ids
            current[-1] -= step * world * page if local_blocks else step % 2
            manager.copy_(blocks)
            seq.copy_(current)
            coefficients = (signs if step == 0 else -signs) if local_blocks else torch.ones_like(signs)
            query[:, :, 0].copy_(coefficients.npu())
            data = torch.full(cache.shape, 1000, dtype=query.dtype)
            for request, length in enumerate(current.tolist()):
                columns = torch.arange(width)
                pages = max(length - 1, 0) // page if local_blocks else (length + page - 1) // page
                columns = columns[columns * world + rank < pages]
                physical = blocks[request, columns // pages_per_block] * pages_per_block + columns % pages_per_block
                data[physical] = 0
                logical = columns * world + rank
                data[physical, :, 0] = (columns if local_blocks else logical)[:, None].to(data.dtype)
                if not local_blocks:
                    data[physical[logical == 0], :, 0] = 0.5
                    if request == requests - 1:
                        # The fourth tail token may displace page zero only after this query can see it.
                        tail = physical[logical == topk]
                        data[tail] = 0
                        data[tail, 3, 0] = 100
            if scales is None:
                cache.copy_(data)
            else:
                quantized, scale = msa_m3_npu._quantize_index_int8(data.npu())
                cache.copy_(quantized)
                scales.copy_(scale.unsqueeze(-1))
            ends = current.repeat_interleave(query_len)
            visible = ((ends - query_len + torch.arange(len(ends)) % query_len + page) // page).clamp_min(0)
            history = (
                torch.minimum((ends - 1).clamp_min(0) // page, (visible - 1).clamp_min(0)) if local_blocks else visible
            )
            limits.copy_(((history + world - 1 - rank).clamp_min(0) // world).int().npu())
            # Local columns are unique; equal scores occur only across owners.
            pages = torch.arange(72).expand(heads, len(ends), -1)
            scores = (pages // world) * coefficients[:, None, None] if local_blocks else pages.float()
            if not local_blocks:
                scores[..., 0] = 0.5
                last_ends = current[-1] - query_len + torch.arange(1, query_len + 1)
                scores[:, -query_len:, topk] = torch.where(last_ends > topk * page + 3, 100.0, 0.0)
            candidates = torch.where(pages < history[None, :, None], pages, -1)
            ordinary = merge_topk_candidates(candidates, scores, topk)
            selected = ordinary
            if local_blocks:
                forced = torch.where(visible > 0, visible - 1, -1)[None, :, None].expand(heads, -1, -1)
                selected = torch.cat((forced, ordinary[..., : topk - 1]), -1)
                boundary = ordinary[0, -1, -1]
                assert boundary // world == ordinary[0, -1, -2] // world
                assert boundary % world != ordinary[0, -1, -2] % world
                assert boundary not in selected[0, -1] and forced[0, -1, 0] in selected[0, -1]
                assert selected[0, -1].unique().numel() == topk
            sentinel = torch.iinfo(torch.int32).max
            expected = torch.where(selected >= 0, selected, sentinel).sort(-1).values
            expected = torch.where(expected == sentinel, -1, expected).int()
            if not local_blocks:
                tail_ids = torch.arange(topk).expand(query_len, -1) + (last_ends > topk * page + 3)[:, None]
                torch.testing.assert_close(expected[0, -query_len:], tail_ids.int(), rtol=0, atol=0)
            return expected[rank * heads // world : (rank + 1) * heads // world]

        def run():
            table = builder._expand_index_block_table(manager)
            if local_blocks:
                torch.sub(seq, 1, out=local_lens)
                local_lens.clamp_min_(0).div_(page, rounding_mode="floor").mul_(page)
            else:
                local_lens.copy_(seq)
            build_local_key_lengths(local_lens, local_lens, world, rank, page)
            return msa_m3_npu.minimax_m3_index_decode_sharded(
                query,
                (cache, scales) if scales is not None else cache,
                table,
                local_lens,
                starts,
                seq,
                query_len,
                topk=topk,
                init_blocks=0,
                local_blocks=local_blocks,
                local_page_limits=limits,
                local_start_loc=start_loc,
            )

        expected = update(0)
        torch.testing.assert_close(run()[0].cpu(), expected, rtol=0, atol=0)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run()
        physical_table = builder._expand_index_block_table(manager)
        assert pages_per_block != 1 or physical_table.data_ptr() == manager.data_ptr()
        # Keep pre-capture inputs alive while both graphs can replay.
        buffers = [
            manager,
            seq,
            physical_table,
            builder.index_page_offsets,
            local_lens,
            limits,
            starts,
            start_loc,
            query,
            cache,
            *([scales] if scales is not None else []),
            *output,
        ]
        return SimpleNamespace(
            update=update,
            graph=graph,
            output=output,
            buffers=buffers,
            pointers=[tensor.data_ptr() for tensor in buffers],
        )

    states = [make_state(8), make_state(1)]
    assert set(states[0].pointers).isdisjoint(states[1].pointers)
    for step in range(3):
        for state in states:
            expected = state.update(step)
            state.graph.replay()
            torch.testing.assert_close(state.output[0].cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(state.output[1].cpu(), (expected >= 0).sum(-1).int(), rtol=0, atol=0)
            assert [tensor.data_ptr() for tensor in state.buffers] == state.pointers
    for state in states:
        state.graph.reset()
    torch.distributed.barrier()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("shape", [(0, 0, 0), (0, 3, 32), (4, 0, 32), (4, 0, 0)])
def test_empty_shape(shape: tuple[int, int, int]) -> None:
    score = torch.empty(shape, dtype=torch.float32, device="npu")
    context = torch.zeros(shape[1], dtype=torch.int32, device="npu")
    indices, counts = index_decode_topk_fused(score, context, 1, 16, shape[-1])
    assert indices.shape == (*shape[:2], 16)
    assert counts.shape == shape[:2]
    assert indices.dtype == counts.dtype == torch.int32
    assert indices.device == counts.device == score.device


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("width", [0, 32])
def test_zero_logical_blocks(width: int) -> None:
    score = torch.empty((4, 8, width), dtype=torch.float32, device="npu")
    context = torch.zeros(8, dtype=torch.int32, device="npu")
    indices, counts = index_decode_topk_fused(score, context, 1, 16, 0)
    assert torch.all(indices == -1)
    assert torch.all(counts == 0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "change,message",
    [
        ({"score_shape": (2, 32)}, "float32 tensor"),
        ({"score_dtype": torch.float16}, "float32 tensor"),
        ({"context_shape": (1, 2)}, "context length"),
        ({"context_dtype": torch.float32}, "context length"),
        ({"context_device": "cpu"}, "same device"),
        ({"decode_query_len": 0}, "Decode tokens"),
        ({"decode_query_len": -1}, "Decode tokens"),
        ({"decode_query_len": 2}, "Decode tokens"),
        ({"context_shape": (0,)}, "Decode tokens"),
        ({"logical_block_count": -1}, "logical block count"),
        ({"logical_block_count": 33}, "logical block count"),
        ({"topk": 0}, "logical block count"),
        ({"topk": -1}, "logical block count"),
        ({"init_blocks": -1}, "non-negative"),
        ({"local_blocks": -1}, "non-negative"),
    ],
)
def test_invalid_inputs(change: dict, message: str) -> None:
    options = dict(change)
    score = torch.empty(
        options.pop("score_shape", (4, 2, 32)),
        dtype=options.pop("score_dtype", torch.float32),
        device="npu",
    )
    context = torch.zeros(
        options.pop("context_shape", (2,)),
        dtype=options.pop("context_dtype", torch.int32),
        device=options.pop("context_device", "npu"),
    )
    kwargs: dict[str, Any] = dict(decode_query_len=1, topk=16, logical_block_count=32, init_blocks=0, local_blocks=1)
    kwargs.update(options)
    with pytest.raises(ValueError, match=message):
        index_decode_topk_fused(score, context, **kwargs)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "context_dtype,query_len,topk,width",
    [
        # Cover both context dtypes and query lengths at each clipping boundary.
        (torch.int32, 1, 16, 33),
        (torch.int32, 4, 32, 16),
        (torch.int64, 1, 32, 16),
        (torch.int64, 4, 16, 33),
        (torch.int32, 1, 1, 1),
        (torch.int64, 4, 1, 1),
        (torch.int64, 1, 16, 7),
        (torch.int32, 4, 16, 7),
    ],
)
def test_block_boundaries(context_dtype: torch.dtype, query_len: int, topk: int, width: int) -> None:
    context = torch.tensor([-query_len, 0, 127, 128, 255, 256, 4095], dtype=context_dtype)
    tokens = context.numel() * query_len
    reference = torch.arange(width, dtype=torch.float32).expand(4, tokens, width).contiguous()
    indices, counts = index_decode_topk_fused(reference.to("npu"), context.to("npu"), query_len, topk, width)
    indices, counts = indices.cpu(), counts.cpu()
    for query in range(tokens):
        visible = max(0, min((int(context[query // query_len]) + query % query_len) // 128 + 1, width))
        count = min(topk, visible)
        assert torch.all(counts[:, query] == count)
        expected = torch.arange(visible - 1, visible - count - 1, -1, dtype=torch.int32)
        for head in range(4):
            assert torch.equal(indices[head, query, :count], expected)
            assert torch.all(indices[head, query, count:] == -1)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 2)])
def test_decode_topk_varying_runtime_parameters(strided: bool, init_blocks: int, local_blocks: int) -> None:
    # Keep model configuration fixed while varying batch shape, widths and MTP.
    heads, topk, block_size = 4, 16, 128
    for requests, query_len, logical_blocks, width in [(1, 1, 3, 4), (3, 4, 17, 32), (2, 1, 8, 16)]:
        tokens = requests * query_len
        reference = torch.arange(heads * tokens * width, dtype=torch.float32).view(heads, tokens, width)
        context = torch.arange(requests, dtype=torch.int32) * block_size + block_size - 1
        score = reference.to("npu")
        context_npu = context.to("npu")
        if strided:
            score_storage = torch.empty((heads, tokens, width * 2), dtype=torch.float32, device="npu")
            score = score_storage[..., ::2]
            score.copy_(reference)
            context_storage = torch.empty(requests * 2, dtype=torch.int32, device="npu")
            context_npu = context_storage[::2]
            context_npu.copy_(context)

        indices, counts = index_decode_topk_fused(
            score, context_npu, query_len, topk, logical_blocks, init_blocks, local_blocks
        )
        indices, counts = indices.cpu(), counts.cpu()
        assert indices.dtype == torch.int32
        assert counts.dtype == torch.int32
        for query in range(tokens):
            visible = min((int(context[query // query_len]) + query % query_len) // block_size + 1, logical_blocks)
            expected_scores = reference[:, query, :visible].clone()
            expected_scores[:, :init_blocks] = 1.0e30
            if local_blocks:
                expected_scores[:, max(visible - local_blocks, 0) :] = 1.0e29
            valid = indices[:, query] >= 0
            assert torch.all(counts[:, query] == min(visible, topk))
            assert torch.equal(valid.sum(-1).to(torch.int32), counts[:, query])
            assert torch.all(indices[:, query][~valid] == -1)
            for head in range(heads):
                selected = indices[head, query][valid[head]].long()
                assert torch.all(selected < visible)
                assert selected.unique().numel() == selected.numel()
                # Compare scores to allow any ordering among forced-score ties.
                actual = expected_scores[head, selected].sort(descending=True).values
                expected = expected_scores[head].topk(min(visible, topk)).values
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "query_len,strided,topk,width",
    [
        # Cover the dedicated TopK-16 path and generic wide/small TopK paths.
        (1, True, 32, 2055),
        (4, True, 16, 513),
        (4, False, 3, 7),
        (1, False, 1, 0),  # Sort an empty selection with active decode tokens.
    ],
)
def test_sorted_decode_indices_match_normalized_selection(query_len: int, strided: bool, topk: int, width: int) -> None:
    context = torch.tensor([-query_len, 0, 127, 128, 255, 65535], dtype=torch.int64, device="npu")
    tokens = context.numel() * query_len
    score = torch.arange(width, dtype=torch.float32, device="npu").expand(1, tokens, width).contiguous()
    if strided:
        storage = torch.empty((1, tokens, width * 2), dtype=score.dtype, device=score.device)
        storage[..., ::2] = score
        score = storage[..., ::2]
        context_storage = torch.empty(context.numel() * 2, dtype=context.dtype, device=context.device)
        context_storage[::2] = context
        context = context_storage[::2]
    unsorted, expected_counts = index_decode_topk_fused(score, context, query_len, topk, width)
    keys = torch.where(unsorted >= 0, unsorted.to(torch.float32), float("inf"))
    ordered = keys.sort(dim=-1).values
    expected = torch.where(ordered == float("inf"), -1, ordered).to(torch.int32)
    actual, counts = index_decode_topk_fused(score, context, query_len, topk, width, sort_indices=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(counts, expected_counts, rtol=0, atol=0)
    assert actual.is_contiguous() and actual.dtype == torch.int32


@pytest.mark.parametrize(
    "requests,query_len,width,context_tokens,strided",
    [
        (10, 8, 512, 65536, True),
        (1, 1, 2055, 263000, False),
        (2, 16, 17, 2047, True),
    ],
)
@pytest.mark.parametrize("context_dtype", [torch.int32, torch.int64])
def test_sorted_decode_model_shapes_and_workspace_contract(
    requests: int, query_len: int, width: int, context_tokens: int, strided: bool, context_dtype: torch.dtype
) -> None:
    # Actual C40/C80 DP8 K7 and historical C88 DP8 K3 geometry, plus maximum-context and
    # supported-width boundary cases. The oracle never calls the fused path.
    heads, topk = 1, 16
    tokens = requests * query_len
    source = torch.arange(width, dtype=torch.float32).expand(heads, tokens, width).contiguous()
    context = torch.full((requests,), context_tokens, dtype=context_dtype)
    if requests > 1:
        context[-1] = -query_len  # FULL graph padding: no visible blocks.
    expected = torch.full((heads, tokens, topk), -1, dtype=torch.int32)
    expected_counts = torch.zeros((heads, tokens), dtype=torch.int32)
    prepared = source.clone()
    for row in range(tokens):
        visible_blocks = max(0, (int(context[row // query_len]) + row % query_len + 128) // 128)
        visible = min(width, visible_blocks)
        prepared[:, row, visible:] = -torch.inf
        if visible:
            prepared[:, row, :1] = 1.0e30
            prepared[:, row, max(0, visible_blocks - 2) : visible] = 1.0e29
        count = min(topk, visible)
        if count:
            selected = prepared[0, row, :visible].topk(count).indices.sort().values.to(torch.int32)
            expected[0, row, :count] = selected
        expected_counts[:, row] = count
    score = source.npu()
    if strided:
        backing = torch.full((heads, tokens, width * 2), -99.0, device="npu")
        score = backing[..., ::2]
        score.copy_(source)
    lengths = context.npu()
    score_metadata = (score.dtype, score.shape, score.stride(), score.data_ptr())
    lengths_metadata = (lengths.dtype, lengths.shape, lengths.stride(), lengths.data_ptr())
    actual, counts = index_decode_topk_fused(score, lengths, query_len, topk, width, 1, 2, sort_indices=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), expected_counts, rtol=0, atol=0)
    assert (score.dtype, score.shape, score.stride(), score.data_ptr()) == score_metadata
    assert (lengths.dtype, lengths.shape, lengths.stride(), lengths.data_ptr()) == lengths_metadata
    torch.testing.assert_close(lengths.cpu(), context, rtol=0, atol=0)
    torch.testing.assert_close(score.cpu(), source if strided else prepared, rtol=0, atol=0)
    if strided:
        assert torch.all(backing[..., 1::2] == -99.0)


@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (1, 2)])
def test_sorted_topk_unaligned_multihead_repeated(init_blocks: int, local_blocks: int, tmp_path) -> None:
    # MiniMax M3/M3.1 select 16 blocks. Exercise an unaligned score width with
    # repeated allocations and compare both paths with an independent CPU oracle.
    import_module("vllm_ascend.ops")
    from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _sort_valid_gbsa_prefix

    heads, requests, query_len, topk, width = 4, 2, 8, 16, 33
    generator = torch.Generator().manual_seed(18426)
    lengths = torch.full((requests,), (width - 1) * 128, dtype=torch.int32, device="npu")
    expected_counts = torch.full((heads, requests * query_len), topk, dtype=torch.int32)
    for trial in range(32):
        source = torch.randn((heads, requests * query_len, width), generator=generator)
        prepared = source.clone()
        prepared[..., :init_blocks] = 1.0e30
        if local_blocks:
            prepared[..., width - local_blocks :] = 1.0e29
        expected = prepared.topk(topk, dim=-1).indices.sort(dim=-1).values.to(torch.int32)
        legacy_score, fused_score = source.npu(), source.npu()
        raw, legacy_counts = index_decode_topk_fused(
            legacy_score, lengths, query_len, topk, width, init_blocks, local_blocks
        )
        legacy = _sort_valid_gbsa_prefix(raw, legacy_counts)
        fused, fused_counts = index_decode_topk_fused(
            fused_score, lengths, query_len, topk, width, init_blocks, local_blocks, sort_indices=True
        )
        actual = {"legacy": legacy.cpu(), "fused": fused.cpu()}
        try:
            for name, ids in actual.items():
                torch.testing.assert_close(ids, expected, rtol=0, atol=0, msg=f"{name}, trial={trial}")
            torch.testing.assert_close(legacy_counts.cpu(), expected_counts, rtol=0, atol=0)
            torch.testing.assert_close(fused_counts.cpu(), expected_counts, rtol=0, atol=0)
            torch.testing.assert_close(legacy_score.cpu(), prepared, rtol=0, atol=0)
            torch.testing.assert_close(fused_score.cpu(), prepared, rtol=0, atol=0)
        except AssertionError:
            torch.save(
                dict(
                    source=source,
                    prepared=prepared,
                    expected=expected,
                    raw=raw.cpu(),
                    legacy_counts=legacy_counts.cpu(),
                    fused_counts=fused_counts.cpu(),
                    **actual,
                ),
                tmp_path / f"unaligned-topk-trial-{trial}.pt",
            )
            raise


def _assert_decode_gbsa_counts(counts, lengths, query_len, heads, width):
    assert counts.is_contiguous() and counts.dtype == torch.int32
    visible = lengths[:, None] - torch.arange(query_len - 1, -1, -1)
    expected = (torch.arange(min(16, width)) * 128 < visible[..., None]).sum(-1, dtype=torch.int32)
    torch.testing.assert_close(counts.cpu(), expected.flatten().expand(heads, -1))


@pytest.mark.parametrize(
    "lengths,query_len,heads,width",
    [
        ([], 1, 1, 16),
        ([129], 1, 1, 0),
        ([0, 127, 128, 129, 4096], 1, 1, 32),
        ([0, 127, 128, 129, 1028, 4096] * 6, 8, 2, 32),  # 288 tokens span two tiles.
    ],
)
def test_decode_gbsa_block_counts(lengths, query_len, heads, width):
    lengths = torch.tensor(lengths, dtype=torch.int32)
    counts = msa_m3_npu._decode_gbsa_block_counts(lengths.npu(), query_len, heads, 16, width)
    _assert_decode_gbsa_counts(counts, lengths, query_len, heads, width)


def test_decode_gbsa_block_counts_replay():
    query_len, heads, width = 7, 2, 3
    lengths = torch.zeros(5, 2, device="npu", dtype=torch.int32)[:, 0]
    args = (lengths, query_len, heads, 16, width)
    msa_m3_npu._decode_gbsa_block_counts(*args)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        counts = msa_m3_npu._decode_gbsa_block_counts(*args)
    for start in (0, 3):
        values = torch.arange(5, dtype=torch.int32) * 128 + start
        lengths.copy_(values.npu())
        graph.replay()
        _assert_decode_gbsa_counts(counts, values, query_len, heads, width)
