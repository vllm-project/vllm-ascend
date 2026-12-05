# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.minimax_m3.ops import msa_m3_npu
from vllm_ascend.ops.triton.msa.msa_m3_index_postprocess import (
    build_index_decode_metadata,
    build_local_index_pages,
    index_decode_topk_fused,
    local_index_candidates,
    merge_index_candidates,
    remap_index_slots,
)


@pytest.mark.parametrize(("width", "stride"), [(0, 2), (17, 2), (1032, 1), (1032, 2), (4099, 2)])
@pytest.mark.parametrize(("shards", "rank"), [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@pytest.mark.parametrize("stripe", [1, 2])
@torch.inference_mode()
def test_sharded_metadata_matches_eager_on_replay(width, stride, shards, rank, stripe):
    page_size = 128
    lengths = torch.tensor([0, 1, 128, 129, width * page_size + 1, width * page_size + 1], dtype=torch.int32)
    if stride == 1:
        lengths = lengths[1:]  # Five requests per DP at C20.
    rows = len(lengths)
    rng = torch.Generator().manual_seed(318)
    table = torch.randint(-5, 9000, (rows, width), dtype=torch.int32, generator=rng)
    table[-2] = shards * torch.arange(width) + rank
    device_table = torch.empty((rows, width * stride), device="npu", dtype=table.dtype)[:, ::stride]
    device_lengths = torch.empty(rows * stride, device="npu", dtype=lengths.dtype)[::stride]
    pages, logical = (torch.empty((rows, width), device="npu", dtype=table.dtype) for _ in range(2))
    local_lengths = torch.empty_like(device_lengths)

    def upload():
        device_table.copy_(table)
        device_lengths.copy_(lengths)

    def build():
        build_local_index_pages(device_table, device_lengths, pages, logical, local_lengths, shards, rank, stripe)

    def check():
        cols = torch.arange(width, dtype=torch.int32)
        global_page = (cols // stripe * shards + rank) * stripe + cols % stripe
        expanded = (table[:, :, None] * shards + torch.arange(shards)).flatten(1)
        restored = expanded[:, ::shards] // shards
        owned = (global_page < (lengths[:, None] - 1) // page_size) & (restored >= 0)
        order = torch.where(owned, cols, cols + width).sort(dim=1).indices
        valid = owned.gather(1, order)
        assert torch.equal(pages.cpu(), torch.where(valid, restored.gather(1, order), 0))
        assert torch.equal(logical.cpu(), torch.where(valid, global_page[order], -1))
        assert torch.equal(local_lengths.cpu(), owned.sum(1, dtype=lengths.dtype) * page_size)

    upload()
    build()
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build()
    buffers = (device_table, pages, logical, local_lengths)
    pointers = [buf.data_ptr() for buf in buffers]
    for length in (129, width * shards * page_size + 1):
        lengths.fill_(length)
        table.copy_(table.flip([1]) + 1)
        upload()
        graph.replay()
        check()
        assert [buf.data_ptr() for buf in buffers] == pointers


@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)] + [(8, 7), (16, 15)])
def test_indexer_dcp_group_slots_on_graph_replay(shards, rank):
    from vllm_ascend.models.minimax_m3.minimax_m3 import _scatter_index_cache
    from vllm_ascend.worker.v2.block_table import AscendBlockTables

    page = 128
    # A scheduled request has contiguous query positions. Span two slot-kernel
    # tiles and a partial third tile, including every TP16 owner.
    positions = torch.arange(2051)
    n = len(positions)
    logical_block_size = page * shards
    block_count = (n + logical_block_size - 1) // logical_block_size
    tables = AscendBlockTables([logical_block_size], 1, n + 2, [block_count], torch.device("npu"))
    req = torch.tensor([0], dtype=torch.int32, device="npu")
    qsl = torch.tensor([0, n], dtype=torch.int32, device="npu")
    pos = positions.npu()
    values = torch.arange(n * page).remainder(251).view(n, page).bfloat16()
    writes = values.npu()
    cache = torch.full((28, page, page), -5, device="npu", dtype=writes.dtype)
    block_ids = list(range(block_count, 0, -1))
    local_slots = torch.empty(n + 2, device="npu", dtype=torch.int64)

    def update():
        tables.append_block_ids(0, (block_ids,), True)
        tables.apply_staged_writes()

    def forward():
        (bt,) = tables.gather_block_tables(req, 1)
        slots = tables.compute_slot_mappings(req, qsl, pos, n + 2)
        remap_index_slots(slots[0], local_slots, shards, rank)
        _scatter_index_cache(cache, writes, local_slots[:n])
        return bt, slots[0]

    update()
    forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        manager_table, slots = forward()
    buffers = (manager_table, slots, local_slots, cache)
    ptrs = [x.data_ptr() for x in buffers]
    assert len(set(ptrs)) == len(ptrs)
    for _ in range(3):
        block_ids.reverse()
        update()
        cache.fill_(-5)
        graph.replay()
        assert manager_table[0, : len(block_ids)].tolist() == block_ids
        logical, offset = positions // page, positions % page
        ids = torch.tensor(block_ids)[logical // shards]
        expected_main = (ids * shards + logical % shards) * page + offset
        expected_index = torch.where(logical % shards == rank, ids * page + offset, -1)
        torch.testing.assert_close(slots[:n].cpu(), expected_main.to(torch.int32))
        torch.testing.assert_close(local_slots[:n].cpu(), expected_index)
        assert (slots[n:] == -1).all() and (local_slots[n:] == -1).all()
        expected = torch.full(cache.shape, -5, dtype=values.dtype)
        owned = expected_index >= 0
        expected.view(-1, page)[expected_index[owned]] = values[owned]
        assert torch.equal(cache.cpu(), expected)
        live_tables = tables.gather_block_tables(req, 1)
        live_slots = tables.slot_mappings
        assert [x.data_ptr() for x in (*live_tables, live_slots[0], local_slots, cache)] == ptrs


@pytest.mark.parametrize("shards,rank", [(tp, rank) for tp in (2, 4) for rank in range(tp)])
@torch.inference_mode()
def test_fused_index_decode_metadata_matches_split_kernels_on_replay(shards, rank):
    rows = 4 if shards == 2 else 7
    width = 132096 // (128 * shards) + 1
    query_len = 8
    rng = torch.Generator().manual_seed(318)
    table = torch.randint(-1, 2800, (rows, width), dtype=torch.int32, generator=rng).npu()
    seq_lens = torch.linspace(8, 131080, rows).int().npu()
    slot_ids = torch.arange(rows * query_len, dtype=torch.int32)
    slots = torch.cat((slot_ids * 128 + 127, torch.full((257,), -1, dtype=slot_ids.dtype))).npu()
    pages, logical = torch.empty_like(table), torch.empty_like(table)
    lengths, contexts = torch.empty_like(seq_lens), torch.empty_like(seq_lens)
    local_slots = torch.empty_like(slots, dtype=torch.int64)
    buffers = (table, seq_lens, slots, pages, logical, lengths, contexts, local_slots)
    pointers = [b.data_ptr() for b in buffers]

    def build():
        build_index_decode_metadata(
            table, seq_lens, pages, logical, lengths, contexts, slots, local_slots, query_len, shards, rank, 1
        )

    expected_pages, expected_logical = torch.empty_like(table), torch.empty_like(table)
    expected_lens, expected_slots = torch.empty_like(lengths), torch.empty_like(local_slots)
    build()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build()

    for offset in (0, 128, 256):
        table.copy_(table.flip(1))
        seq_lens.add_(offset)
        slots[1 : rows * query_len : 2].add_(offset)
        graph.replay()
        build_local_index_pages(table, seq_lens, expected_pages, expected_logical, expected_lens, shards, rank, 1)
        remap_index_slots(slots, expected_slots, shards, rank)
        for actual, expected in (
            (pages, expected_pages),
            (logical, expected_logical),
            (lengths, expected_lens),
            (contexts, seq_lens - query_len),
            (local_slots, expected_slots),
        ):
            assert torch.equal(actual.cpu(), expected.cpu())
        assert (local_slots[rows * query_len :] == -1).all()
        assert [b.data_ptr() for b in buffers] == pointers


@pytest.mark.parametrize("decode", [False, True])
def test_multihead_transfer_cache_attention(decode):
    # Two KV heads per TP2 rank. Keep the two physical blocks in reverse
    # logical order so a head/token or physical-page mix-up changes the output.
    rng = torch.Generator().manual_seed(112)
    q = torch.randn(3, 32, 128, generator=rng).bfloat16()
    k, v = (torch.randn(2, 2, 128, 128, generator=rng).bfloat16() for _ in range(2))
    ids = torch.tensor([[1, 0]], dtype=torch.int32)
    seq = torch.tensor([131], dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 3], dtype=torch.int32, device="npu")
    prefix = torch.tensor([128], dtype=torch.int32, device="npu")
    topk = torch.tensor([0, 1] + [-1] * 14, dtype=torch.int32).expand(2, 3, 16).contiguous().npu()
    nq, cache, bt = q.npu(), (k.npu(), v.npu()), ids.npu()
    out = torch.empty_like(nq)
    scale = 128**-0.5
    if decode:
        msa_m3_npu.minimax_m3_sparse_attn_decode(nq, cache, topk, bt, seq, 2, scale, out, 3)
    else:
        msa_m3_npu.minimax_m3_sparse_attn(nq, cache, topk, bt, cu, seq, prefix, 3, 2, scale, out)
    k, v = (x[ids[0].long()].transpose(1, 2).reshape(-1, 2, 128).repeat_interleave(16, dim=1).float() for x in (k, v))
    expected = []
    for i, query in enumerate(q.float()):
        end = 129 + i
        weights = (k[:end] * query).sum(-1).mul(scale).softmax(dim=0)
        expected.append((v[:end] * weights[:, :, None]).sum(0))
    torch.testing.assert_close(out.cpu().float(), torch.stack(expected), atol=0.012, rtol=0.025)


@pytest.mark.parametrize(("init", "local"), [(0, 1), (2, 3)])
@pytest.mark.parametrize("logical_ids_sorted", [False, True])
@pytest.mark.parametrize("tp", [2, 4])
def test_sharded_index_selection_matches_global_order(init, local, logical_ids_sorted, tp):
    heads, topk, query_len, width = 4, 16, 8, 1034
    context = torch.tensor([-8, 126, 2047, 127997], dtype=torch.int32)
    context_npu = context.npu()
    tokens = context.numel() * query_len
    rng = torch.Generator().manual_seed(2026)
    global_scores = torch.randint(-4, 4, (heads, tokens, width), generator=rng).float()
    # Shuffle pages across at least two owners, including an empty TP4 shard.
    owners = torch.randint(0, max(2, tp - 1), (context.numel(), width), generator=rng)
    # Exercise a rank with multiple occupied tiles, including negative cutoffs.
    owners[-1, :640] = 0
    global_scores[:, -query_len:] -= 8
    global_scores[:, 2 * query_len] = -torch.inf
    chunks = []
    for rank in range(tp):
        ids = torch.full((context.numel(), width), -1, dtype=torch.int32)
        for request, prefix in enumerate(context.tolist()):
            history = max(0, (prefix + query_len - 1) // 128)
            owned = torch.nonzero(owners[request, :history] == rank).flatten()
            if not logical_ids_sorted:
                owned = owned[torch.randperm(owned.numel(), generator=rng)]
            ids[request, : len(owned)] = owned.int()
        columns = ids.repeat_interleave(query_len, dim=0).unsqueeze(0).expand(heads, -1, -1)
        scores = global_scores.gather(-1, columns.clamp_min(0).long())
        chunks.append(
            local_index_candidates(
                scores.npu(),
                ids.npu(),
                context_npu,
                query_len,
                topk,
                init,
                local,
                logical_ids_sorted=logical_ids_sorted,
            )
        )
    gathered = torch.cat(chunks, dim=0)
    for rank in range(tp):
        indices, counts = merge_index_candidates(gathered, context_npu, query_len, tp, rank, init, local)
        indices, counts = indices.cpu(), counts.cpu()
        local_heads = heads // tp
        assert indices.shape == (local_heads, tokens, topk) and counts.shape == (local_heads, tokens)
        for q in range(tokens):
            visible = max(0, (int(context[q // query_len]) + q % query_len + 128) // 128)
            local_start = max(visible - local, 0)
            prefix = min(init, local_start)
            forced = [*range(prefix), *range(local_start, visible)]
            for head in range(local_heads):
                scores = global_scores[rank * local_heads + head, q].tolist()
                history = sorted(range(prefix, local_start), key=lambda j: (-scores[j], j))
                expected = sorted(forced + history[: topk - len(forced)])
                assert counts[head, q].item() == len(expected)
                assert indices[head, q].tolist() == expected + [-1] * (topk - len(expected))


@pytest.mark.parametrize("topk", [16, 24])
@pytest.mark.parametrize("installed", [False, True], ids=["contract", "installed"])
def test_sharded_native_topk_matches_global_history(monkeypatch, topk, installed):
    if installed and not msa_m3_npu._can_use_index_score_topk_fusion(topk):
        pytest.skip("Installed MsaIndexScore does not expose fused TopK")
    width, heads, query_len, init, local = 64, 4, 8, 2, 4
    context = torch.tensor([-query_len, 126, 20 * 128 - 3, 60 * 128 - 3], dtype=torch.int32)
    tokens = len(context) * query_len
    ids = torch.full((len(context), width), -1, dtype=torch.int32)
    table = torch.zeros_like(ids)
    lengths = torch.zeros_like(context)
    for row, length in enumerate(context.tolist()):
        owned = [j for j in range(max(0, (length + query_len - 1) // 128)) if j % 3 != 2]
        ids[row, : len(owned)] = torch.tensor(owned, dtype=torch.int32)
        table[row, : len(owned)] = (7 * ids[row, : len(owned)] + 3) % width
        lengths[row] = 128 * len(owned)
    signs = [1, 0, -1, 1]
    query = torch.zeros((tokens, heads, 128), dtype=torch.bfloat16)
    query[:, :, 0] = torch.tensor(signs)
    # The largest raw scores belong to forced blocks; head 1 ties every page.
    scores = [12 if j < init or 55 <= j < 60 else j % 4 - 3 for j in range(width)]
    kv = torch.zeros((width, 128, 128), dtype=torch.bfloat16)
    for j, score in enumerate(scores):
        kv[(7 * j + 3) % width, :, 0] = score
    native = msa_m3_npu._minimax_m3_index_score_topk
    calls = []
    if not installed:
        logical = ids.repeat_interleave(query_len, dim=0)
        raw = (torch.tensor(scores)[logical.clamp_min(0)] * torch.tensor(signs)[:, None, None]).float()
        raw.masked_fill_(logical < 0, -torch.inf)
        chosen = raw.argsort(dim=-1, descending=True, stable=True)[..., :topk].sort(dim=-1).values
        cols = torch.where(logical.expand_as(raw).gather(-1, chosen) >= 0, chosen, -1).int().npu()
        values = raw.gather(-1, chosen).npu()
        monkeypatch.setattr(msa_m3_npu, "_can_use_index_score_topk_fusion", lambda k: True)
        monkeypatch.setattr(import_module("vllm_ascend.models.minimax_m3.msa_m3"), "_CANN_INDEX_SCORE_AVAILABLE", True)

    def checked_native(*args, **kwargs):
        assert kwargs["return_values"] and kwargs["topk"] == topk
        calls.append(topk)
        return native(*args, **kwargs) if installed else (cols, values)

    monkeypatch.setattr(msa_m3_npu, "_minimax_m3_index_score_topk", checked_native)
    group = SimpleNamespace(world_size=1, rank_in_group=0, all_gather=lambda tensor, dim: tensor)
    monkeypatch.setattr(msa_m3_npu, "get_tp_group", lambda: group)
    indices, counts = msa_m3_npu.minimax_m3_index_decode_sharded(
        query.npu(),
        kv.npu(),
        table.npu(),
        ids.npu(),
        lengths.npu(),
        (torch.arange(len(context) + 1, dtype=torch.int32) * query_len).npu(),
        context.npu(),
        query_len,
        topk=topk,
        init_blocks=init,
        local_blocks=local,
        logical_ids_sorted=True,
    )
    assert calls == [topk]
    indices, counts = indices.cpu(), counts.cpu()
    for head, sign in enumerate(signs):
        for token in range(tokens):
            row, offset = divmod(token, query_len)
            visible = max(0, (int(context[row]) + offset + 128) // 128)
            start = max(0, visible - local)
            forced = [*range(min(init, start)), *range(start, visible)]
            history = [j for j in ids[row].tolist() if init <= j < start]
            best = sorted(history, key=lambda j: (-scores[j] * sign, j))[: topk - len(forced)]
            expected = sorted(forced + best)
            assert counts[head, token].item() == len(expected)
            assert indices[head, token].tolist() == expected + [-1] * (topk - len(expected))


def test_sharded_index_selection_uses_dense_history_score(monkeypatch):
    # One worker isolates the toolchain's real raw MsaIndexScore/Triton scorer;
    # the four-rank candidate exchange is covered above.
    events = []

    def gather(tensor, dim):
        assert dim == 0
        events.append("gather")
        return tensor

    monkeypatch.setattr(
        msa_m3_npu, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0, all_gather=gather)
    )
    width, heads, query_len, topk = 32, 4, 8, 16
    context = torch.tensor([2046, 3836, -query_len], dtype=torch.int32)
    tokens = len(context) * query_len
    iq = torch.zeros((tokens, heads, 128), dtype=torch.bfloat16)
    signs = torch.tensor([1, -1, 1, -1], dtype=torch.bfloat16)
    iq[:, :, 0] = signs
    kv = torch.zeros((width, 128, 128), dtype=torch.bfloat16)
    kv[:, :, 0] = torch.arange(width)[:, None]
    ids = torch.full((len(context), width), -1, dtype=torch.int32)
    history = ((context + query_len - 1) // 128).clamp_min(0)
    for row, n in enumerate(history.tolist()):
        ids[row, :n] = torch.arange(n - 1, -1, -1)
    physical = (7 * ids + 3) % width
    indices, counts = msa_m3_npu.minimax_m3_index_decode_sharded(
        iq.npu(),
        kv.npu(),
        physical.npu(),
        ids.npu(),
        (history * 128).npu(),
        (torch.arange(len(context) + 1, dtype=torch.int32) * query_len).npu(),
        context.npu(),
        query_len,
        topk=topk,
        init_blocks=0,
        local_blocks=1,
        before_gather=lambda: events.append("qkv"),
    )
    assert events == ["qkv", "gather"]
    indices, counts = indices.cpu(), counts.cpu()
    for head in range(heads):
        for q in range(tokens):
            own = (int(context[q // query_len]) + q % query_len) // 128
            selected = sorted(range(own), key=lambda j: -int(signs[head]) * ((7 * j + 3) % width))[: topk - 1]
            expected = sorted([own, *selected]) if own >= 0 else []
            assert counts[head, q].item() == len(expected)
            assert indices[head, q].tolist() == expected + [-1] * (topk - len(expected))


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
