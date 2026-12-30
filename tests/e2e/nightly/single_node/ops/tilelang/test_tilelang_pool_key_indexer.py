# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


_SELECT_LAYOUT = (4, 2048, 32)


@pytest.fixture(scope="module")
def pool_ops():
    return pytest.importorskip("vllm_ascend.ops.tilelang.pool_key_indexer.pool_key_indexer")


def _warm_stage(ops, device, stage, *args):
    kernel = ops.pool_key_kernel(device)
    key = ops.PoolKeyCompileKey(stage, args)
    kernel.compile(key)
    if key.split:
        kernel.compile(key._replace(stage="merge"))
    return kernel.executor(key)


def _warm_and_capture(fn, *args, **kwargs):
    fn(*args, **kwargs)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = fn(*args, **kwargs)
    return graph, result


def _replay(graph, output):
    graph.replay()
    return output.cpu()


def test_ragged_pool_key_indexer(pool_ops):
    pool, topk, page = _SELECT_LAYOUT
    torch.manual_seed(143)
    selected = topk // pool
    lengths = [0, 1, 6, 0, 2]
    ends = torch.tensor(lengths).cumsum(0)
    positions = torch.tensor([0, *(selected * pool - 2 + i for i in range(6)), 2105 * pool - 1, 2105 * pool, -1])
    columns = (2105 + page - 1) // page
    physical = 2 * columns
    table = torch.stack([torch.randperm(physical)[:columns] for _ in lengths]).int()
    q = torch.randn(len(positions), 32, 128).bfloat16().npu()
    weights = torch.randn(32, len(positions)).bfloat16().T
    keys = torch.randn(physical, page + 1, 1, 128).to(torch.float8_e4m3fn)
    scales = torch.rand(physical, page + 5) + 0.1
    k_device = keys.npu()[:, :page]
    s_device = scales.npu()[:, :page]
    torch_npu = pytest.importorskip("torch_npu")
    q8, descale = torch_npu.npu_dynamic_quant(q, dst_type=torch.float8_e4m3fn)
    queries = q8.cpu().float()
    factors = descale.cpu().float() * weights.float()
    guard = torch.full((len(q) + 2, 2176), -77, device=q.device, dtype=torch.int32)
    kernel = pool_ops.pool_key_kernel(q.device)
    _warm_stage(pool_ops, q.device, "factors")
    kernel.compile(pool_ops._score_key(k_device, s_device))
    kernel.compile(pool_ops._selector_key(page, len(q), pool_ops._score_capacity(columns * page), guard.shape[1]))
    assert pool_ops.select_pools(
        q, weights.npu(), k_device, s_device, table.npu(), page, ends.npu(), positions.npu(), guard[1:-1]
    )
    actual = guard[1:-1].cpu()
    request_keys = keys.float()[table, :page, 0].flatten(1, 2)
    request_scales = scales[table, :page].flatten(1)
    start = 0
    for req, stop in enumerate(ends.tolist()):
        for row in range(start, stop):
            full, tail = divmod(int(positions[row]) + 1, pool)
            count = min(full, selected)
            if count:
                ids = actual[row, : count * pool].view(count, pool)
                pools = ids[:, 0].long() // pool
                torch.testing.assert_close(ids.long(), pools[:, None] * pool + torch.arange(pool))
                assert pools.unique().numel() == count and pools.min() >= 0 and pools.max() < full
                dot = request_keys[req, :full] @ queries[row].T
                scores = (dot.relu() @ factors[row]) * request_scales[req, :full]
                torch.testing.assert_close(
                    scores[pools].sort().values, scores.topk(count).values.flip(0), atol=3e-4, rtol=2e-5
                )
            off = count * pool
            torch.testing.assert_close(actual[row, off : off + tail].long(), full * pool + torch.arange(tail))
            assert (actual[row, off + tail :] == -1).all()
        start = stop
    assert (actual[-1] == -1).all()
    guards = guard.cpu()
    assert (guards[[0, -1]] == -77).all()
    assert (guards[1:-1, topk + pool - 1 :] == -1).all()


def test_pool_factors_match_zero_scale_fallback(pool_ops):
    weights = torch.arange(-80, 80, dtype=torch.bfloat16).reshape(5, 32)
    scales = torch.linspace(0, 1, weights.numel()).reshape_as(weights)
    scales[::2, ::3] = 0
    result = torch.empty_like(scales, device="npu")
    _warm_stage(pool_ops, result.device, "factors")(weights.npu(), scales.npu(), result)
    expected = weights.float() * scales.masked_fill(scales == 0, 1.0)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_score_replay_repartitions_ragged_history(pool_ops):
    rows, tiles_per_row = 30, 97
    page, pool, group = 32, 4, 6
    capacity = tiles_per_row * 128
    tokens = rows
    pages = capacity // page
    row_queries = (torch.arange(tokens) % 4 + 1).float().unsqueeze(1)
    q = row_queries.unsqueeze(-1).expand(-1, 32, 128).contiguous().npu().to(torch.float8_e4m3fn)
    scales = torch.arange(1, capacity + 1, dtype=torch.float32).view(pages, page)
    # Vary K across adjacent tiles to expose stale reads even if the scale is correct.
    keys = scales.remainder(13) - 6
    k = keys.unsqueeze(-1).expand(-1, -1, 128).contiguous().npu().to(torch.float8_e4m3fn)
    row_weights = torch.arange(1, tokens + 1, dtype=torch.float32).unsqueeze(1)
    factors = row_weights.expand(-1, 32).contiguous().npu()
    row_gains = row_queries * row_weights
    table = torch.arange(pages, dtype=torch.int32).repeat(5, 1)
    table[1::2] = table[1::2].flip(1)
    table[:, 4::13] = -1
    valid = (table >= 0) & (table < pages)
    pool_scores = (keys.relu() * scales * (32 * 128))[table.clamp(0, pages - 1).long()]
    pool_scores[~valid] = -torch.inf
    ragged = [6, 12, 18, 22, 23]
    aligned = [6, 12, 18, 24, 30]
    ends = torch.tensor(ragged, device="npu", dtype=torch.int64)
    pos = torch.full((tokens,), capacity * pool - 1, device="npu", dtype=torch.int64)
    scores = torch.empty((rows, capacity), device="npu")
    args = q, k, factors, scales.npu(), table.npu(), ends, pos, scores, 0, group
    score = _warm_stage(pool_ops, q.device, "score", page, k.stride(0), page)
    graph, _ = _warm_and_capture(score, *args)
    cases = [
        (aligned, [8] * 5),
        (ragged, [5, 37, 5, 7, 9]),
        ([6, 12, 18, 18, 18], [32] * 5),
        (aligned, [8, 8, 8, 8, 97]),
    ]
    for boundaries, tiles in cases:
        expected = torch.full((tokens, capacity), -77.0)
        positions = torch.full((tokens,), -1, dtype=torch.int64)
        start = 0
        for req, (stop, count) in enumerate(zip(boundaries, tiles)):
            visible = count * 128
            positions[start:stop] = visible * pool - 1
            expected[start:stop, :visible] = row_gains[start:stop] * pool_scores[req].flatten()[:visible]
            start = stop
        ends.copy_(torch.tensor(boundaries))
        pos.copy_(positions)
        scores.fill_(-77.0)
        torch.testing.assert_close(_replay(graph, scores), expected, atol=0, rtol=0)


def _pool_selector(pool_ops, scores, output):
    rows, capacity = scores.shape
    key = pool_ops._selector_key(_SELECT_LAYOUT[2], rows, capacity, output.shape[1])
    return _warm_stage(pool_ops, scores.device, key.stage, *key.params)


@pytest.mark.parametrize("pitch", [2056, 2176])
def test_long_history_handles_skewed_scores_and_padding(pool_ops, pitch):
    rows, capacity = 6, 32768
    pool, topk, page = _SELECT_LAYOUT
    logical = torch.arange(capacity)
    run, lane = logical // 512, logical % 512
    scores = (logical % 97).float()
    scores[logical % 199 == 0] = 4000
    scores = torch.where(run < 8, torch.where(lane < 192, 3000 - lane, -100).float(), scores)
    scores[logical % 127 == 0] = -torch.inf
    device_scores = scores.repeat(rows, 1).npu()
    pos = torch.tensor([capacity * pool - 1 + i % pool for i in range(rows)], dtype=torch.int64).npu()
    ends = torch.tensor([0, rows - 1], dtype=torch.int64).npu()
    table = torch.arange(capacity // page, dtype=torch.int32).repeat(2, 1).npu()
    storage = torch.full((rows + 2, pitch), -77, dtype=torch.int32, device="npu")
    select = _pool_selector(pool_ops, device_scores, storage)
    graph, _ = _warm_and_capture(select, device_scores, pos, ends, table, storage[1:-1], 0, table.shape[1])
    result = _replay(graph, storage)
    expected = scores.topk(topk // pool).values
    for r in range(rows - 1):
        packed = result[r + 1, :topk].view(-1, pool).long()
        picked = packed[:, 0] // pool
        assert picked.unique().numel() == topk // pool
        torch.testing.assert_close(scores[picked], expected, rtol=0, atol=0)
        torch.testing.assert_close(packed, picked[:, None] * pool + torch.arange(pool))
        tail = r % pool
        torch.testing.assert_close(result[r + 1, topk : topk + tail].long(), capacity * pool + torch.arange(tail))
        assert (result[r + 1, topk + tail :] == -1).all()
    assert (result[-2] == -1).all() and (result[[0, -1]] == -77).all()

    counts = torch.tensor([513, 2176, 2177, 4096, 4097, capacity])
    mixed = torch.randperm(capacity, generator=torch.Generator().manual_seed(143)).float().repeat(rows, 1)
    mixed[1].neg_()
    mixed[2].fill_(1.0)
    mixed[3, :page] = -torch.inf
    device_scores.copy_(mixed)
    ends.fill_(rows)
    pos.copy_(counts * pool - 1)
    result = _replay(graph, storage)
    for r, count in enumerate(counts.tolist()):
        picked = result[r + 1, :topk:pool].long() // pool
        assert picked.min() >= 0 and picked.max() < count and picked.unique().numel() == topk // pool
        torch.testing.assert_close(mixed[r, picked], mixed[r, :count].topk(topk // pool).values, rtol=0, atol=0)
    assert (result[1:-1, topk:] == -1).all() and (result[[0, -1]] == -77).all()


def test_wide_pool_selection_replays_across_histogram_tiles(pool_ops):
    rows, capacity = 36, 263296
    pool, topk, page = _SELECT_LAYOUT
    tile = pool_ops._RESIDENT_POOL_CAPACITY
    scores = torch.full((rows, capacity), -torch.inf, device="npu")
    positions = torch.full((rows,), -1, dtype=torch.int64, device="npu")
    ends = torch.tensor([rows], dtype=torch.int64, device="npu")
    table = torch.arange(capacity // page, dtype=torch.int32, device="npu").unsqueeze(0)
    out = torch.empty((rows, 2176), dtype=torch.int32, device="npu")
    select = _pool_selector(pool_ops, scores, out)
    graph, _ = _warm_and_capture(select, scores, positions, ends, table, out, 0, table.shape[1])

    source = torch.arange(capacity, dtype=torch.float32)
    counts = torch.tensor([tile - 1, tile + 1, 2 * tile + 17, 262144])
    values = source.repeat(len(counts), 1)
    values[1].neg_()
    values[2, :topk] += capacity
    values[3] = torch.randperm(capacity, generator=torch.Generator().manual_seed(143)).float()
    scores[: len(counts)].copy_(values)
    positions[: len(counts)].copy_(counts * pool)
    result = _replay(graph, out)
    for r, count in enumerate(counts.tolist()):
        valid = values[r, :count]
        size = min(topk // pool, int(valid.isfinite().sum()))
        expected = valid.topk(size).indices
        torch.testing.assert_close(result[r, : size * pool : pool].long(), expected * pool)
        assert (result[r, size * pool : topk] == -1).all()
        assert result[r, topk] == count * pool and (result[r, topk + 1 :] == -1).all()
    assert (result[len(counts) :] == -1).all()

    positions.fill_(2176 * pool - 1)
    scores[:, :2176].copy_(source[:2176].repeat(rows, 1))
    result = _replay(graph, out)
    expected = torch.arange(2175, 2175 - topk // pool, -1) * pool
    torch.testing.assert_close(result[:, :topk:pool].long(), expected.expand(rows, -1))
    assert (result[:, topk:] == -1).all()
