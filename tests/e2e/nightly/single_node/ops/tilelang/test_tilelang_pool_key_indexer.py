# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.pool_key_indexer.pool_cache_layout import score_hint_args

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


def _warm_selection(ops, inputs, table, output=None, bound=None, hint=None, *, joint=False):
    query, key, _, scales = inputs
    plan = ops._selection_plan(
        key,
        scales,
        *_SELECT_LAYOUT[:2],
        output,
        query.shape[0],
        table.shape,
        bound,
        hint.numel() if hint is not None else 0,
        joint,
    )
    ops.pool_key_kernel(key.device).compile_many(plan.keys())


def _warm_and_capture(fn, *args, **kwargs):
    fn(*args, **kwargs)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = fn(*args, **kwargs)
    return graph, result


def _replay(graph, output):
    graph.replay()
    return output.cpu()


def _unit_inputs(rows, pages, page):
    query = torch.ones((rows, 32, 128), dtype=torch.bfloat16, device="npu")
    weights = torch.ones((rows, 32), dtype=torch.bfloat16, device="npu")
    keys = torch.ones((pages, page, 1, 128), dtype=torch.bfloat16, device="npu").to(torch.float8_e4m3fn)
    scales = torch.arange(1, pages * page + 1, device="npu", dtype=torch.float32).view(pages, page)
    return query, keys, weights, scales


def test_eager_visible_pool_bound_ignores_reserved_pages(pool_ops):
    rows, page, pool, topk = 8, 32, 4, 2048
    inputs = _unit_inputs(rows, 65, page)
    ends = torch.tensor([rows], device="npu", dtype=torch.int64)
    first_position = 65529
    max_visible_pools = (first_position + rows) // pool
    columns = (max_visible_pools + page - 1) // page
    reserved = torch.full((1, 8199), 64, dtype=torch.int32, device="npu")
    reserved[0, :columns] = torch.arange(columns, device="npu", dtype=torch.int32) % 64
    reserved[0, 7] = -1
    assert pool_ops.supports_pool_score_workspace(4032, reserved.shape[1], page, max_visible_pools)
    assert not pool_ops.supports_pool_score_workspace(4032, reserved.shape[1], page, None)

    def compare(start, output=None, hint=None):
        positions = torch.arange(start, start + rows, device="npu", dtype=torch.int64)
        bound = (start + rows) // pool
        narrow = reserved[:, : (bound + page - 1) // page]
        args = ends, positions, pool, topk
        _warm_selection(pool_ops, inputs, narrow)
        _warm_selection(pool_ops, inputs, reserved, output, bound, hint)
        expected = pool_ops.pool_key_indexer(*inputs, narrow, *args)
        actual = pool_ops.pool_key_indexer(
            *inputs, reserved, *args, output, max_visible_pools=bound, uniform_score_tiles=hint
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return actual

    storage = torch.full((rows + 2, 2176), -77, dtype=torch.int32, device="npu")
    actual = compare(first_position, storage[1:-1])
    result = storage.cpu()
    assert (result[[0, -1]] == -77).all() and (result[1:-1, topk + pool - 1 :] == -1).all()
    assert actual[-1, 0, topk].cpu() == 65536 and (actual[-1, 0, topk + 1 :] == -1).all()
    assert (actual[-2, 0, topk:] == -1).all()
    assert actual[-3, 0, topk].cpu() == 65532

    # Cross the ranking boundary with the same reserved table and a sub-tile tail.
    compare(topk - 1, hint=torch.ones(1, device="npu", dtype=torch.int64))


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
    args = q, k_device, weights.npu(), s_device, table.npu(), ends.npu(), positions.npu(), pool, topk
    _warm_selection(pool_ops, args[:4], table, guard[1:-1])
    _warm_selection(pool_ops, args[:4], table, joint=True)
    actual = pool_ops.pool_key_indexer(*args, guard[1:-1]).cpu()[:, 0]
    prepared = pool_ops.pool_key_indexer(*args, prepared=(q8, factors.npu())).cpu()[:, 0]
    torch.testing.assert_close(prepared, actual, rtol=0, atol=0)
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


@pytest.mark.parametrize("query_length", [1, 6])
def test_uniform_score_hint_tracks_all_requests_on_replay(query_length):
    keypool_metadata = pytest.importorskip("vllm_ascend.ops.triton.glm5_next_cann_keypool")
    requests = keypool_metadata.METADATA_REQUEST_BLOCK + 2
    tokens = requests * query_length

    def allocate(size, dtype=torch.int64):
        return torch.empty(size, device="npu", dtype=dtype)

    common = SimpleNamespace(
        num_reqs=requests,
        num_actual_tokens=tokens,
        positions=torch.arange(tokens, device="npu"),
        slot_mapping=torch.arange(tokens, device="npu"),
        query_start_loc=torch.arange(requests + 1, device="npu", dtype=torch.int32) * query_length,
        seq_lens=torch.full((requests,), 4096, device="npu", dtype=torch.int32),
    )
    buffers = SimpleNamespace(
        positions=allocate(tokens),
        slot_mapping=allocate(tokens),
        seq_lens=allocate(requests),
        raw_seq_lens=allocate(requests, torch.int32),
        query_start_loc=allocate(requests + 1, torch.int32),
        cum_query_lens=allocate(requests),
        start_pos=allocate(requests, torch.int32),
        pool_tail=allocate(requests),
        start_offsets=allocate(requests, torch.int32),
        pooled_slot_mapping=allocate(tokens + 1),
        uniform_score_tiles=allocate(requests + 2),
    )
    args = score_hint_args(tokens, requests, buffers.uniform_score_tiles)
    _, _, pool_group, tile_width = args
    graph, _ = _warm_and_capture(
        keypool_metadata.build_keypool_metadata, common, buffers, tokens, tokens, 128, 4, *args
    )
    for index, length, expected in [(1, 4096, 1), (7, 131072, 0), (requests - 1, 8192, 0), (7, 4096, 1)]:
        common.seq_lens.fill_(4096)
        common.seq_lens[index] = length
        hint = _replay(graph, buffers.uniform_score_tiles)
        assert hint[0] == (expected and pool_group % query_length == 0)
        tiles = (common.seq_lens.cpu() // 4 + tile_width - 1) // tile_width
        assert hint[1] == 0
        torch.testing.assert_close(hint[2:], tiles.cumsum(0) * ((query_length + 1) // 2))
    common.query_start_loc[1] = 0
    hint = _replay(graph, buffers.uniform_score_tiles)
    assert hint[0] == 0
    assert hint[1] == (0 if 2 * query_length <= pool_group else -1)
    assert hint[2] == 0


@pytest.mark.parametrize("has_hint", [True, False])
def test_score_replay_repartitions_ragged_history(pool_ops, has_hint):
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
    uniform = torch.zeros(table.shape[0] + 2 if has_hint else 1, dtype=torch.int64, device="npu")
    if has_hint:
        uniform[1] = -1
    args = q, k, factors, scales.npu(), table.npu(), ends, pos, uniform, scores, 0, group
    score = _warm_stage(
        pool_ops,
        q.device,
        "score",
        page,
        pool,
        512,
        group if has_hint else pool_ops.MAX_SCORE_ROWS,
        k.stride(0),
        page,
        1,
        True,
        True,
        has_hint,
        pool_ops._fits_score_pipeline((rows + group - 1) // group, capacity),
        has_hint,
    )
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
        same_tiles = len(set(tiles)) == 1
        if has_hint:
            uniform[0] = int(boundaries == aligned and same_tiles)
            lengths = torch.tensor([0, *boundaries]).diff()
            uniform[1] = 0 if lengths.max() <= group else -1
            work = torch.tensor(tiles) * ((lengths + 1) // 2)
            uniform[2:].copy_(work.cumsum(0))
        else:
            uniform.fill_(int(same_tiles))
        scores.fill_(-77.0)
        torch.testing.assert_close(_replay(graph, scores), expected, atol=0, rtol=0)


def _pool_selector(pool_ops, scores, output):
    rows, capacity = scores.shape
    key = pool_ops._selector_key(*_SELECT_LAYOUT, rows, capacity, output.shape[1])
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


def _store_one_pool(pool_ops, keys, projected, ape, *, pairwise_prob_sum=False):
    cache = torch.zeros((1, 32, 128), dtype=torch.uint8, device="npu")
    scales = torch.full((1, 32), -1.0, device="npu")
    tail = torch.zeros((1, 8, 256), device="npu")
    unused = torch.full((1, 4), -1, dtype=torch.int64, device="npu")
    starts = torch.tensor([0, 4], dtype=torch.int32, device="npu")
    offsets = torch.tensor([0], dtype=torch.int32, device="npu")
    slots = torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device="npu")
    store = _warm_stage(
        pool_ops,
        cache.device,
        "store",
        32,
        cache.stride(0),
        scales.stride(0),
        tail.stride(0),
        tail.shape[1],
        0,
        False,
        pairwise_prob_sum,
    )
    store(keys, projected, ape, starts, offsets, slots, unused, tail, cache, scales, unused, unused)
    return cache, scales


def test_keypool_rounds_after_fused_accumulation(pool_ops):
    keys = torch.zeros((4, 128), dtype=torch.float32)
    keys[:, 0] = torch.tensor([-0.25848251581192017, -1.5723247528076172, 0.293460488319397, -3.163482427597046])
    projected = torch.zeros((4, 256), dtype=torch.bfloat16)
    projected[:, 128] = torch.tensor([0, 1, 2, -1])
    cache, scales = _store_one_pool(pool_ops, keys.npu(), projected.npu(), torch.zeros_like(keys, device="npu"))
    # These keys straddle a BF16 midpoint. Rounding each product separately gives a magnitude of 0.30859375.
    torch.testing.assert_close(scales[0, 0].cpu(), torch.tensor(0.306640625 / 448), rtol=1e-6, atol=0)
    assert cache[0, 0, 0].item() == 0xFE
    assert (scales[0, 1:] == -1).all()


@pytest.mark.parametrize(("pairwise_prob_sum", "peak"), [(False, 1.0), (True, 255.0 / 256.0)])
def test_keypool_softmax_preserves_pairwise_rounding(pool_ops, pairwise_prob_sum, peak):
    device = torch.device("npu")
    key = torch.zeros((4, 128), device=device)
    key[0, 0] = 1
    projected = torch.zeros((4, 256), dtype=torch.bfloat16, device=device)
    ape = torch.zeros_like(key)
    # The sum order puts the first probability on opposite sides of a BF16 midpoint.
    ape[:, 0] = torch.tensor([0.0, -14.70361328125, -6.236572265625, -18.13720703125], device=device)
    cache, scales = _store_one_pool(pool_ops, key, projected, ape, pairwise_prob_sum=pairwise_prob_sum)
    torch.testing.assert_close(scales[0, 0].cpu(), torch.tensor(peak / 448), rtol=1e-6, atol=0)
    assert cache[0, 0, 0].item() == 0x7E and (scales[0, 1:] == -1).all()


@pytest.mark.parametrize(("one_request", "speculative"), [(False, True), (True, True), (True, False)])
def test_pool_update_replays_with_live_tail_and_slots(pool_ops, one_request, speculative):
    device = torch.device("npu")

    def tensor(values, dtype=torch.int64):
        return torch.tensor(values, device=device, dtype=dtype)

    projected = torch.zeros((9, 256), dtype=torch.bfloat16, device=device)
    bias = torch.arange(-64, 64, dtype=torch.float32, device=device) / 64
    gamma = torch.ones_like(bias)
    ape = torch.zeros((4, 128), device=device)
    # One more complete pool than the 2048-token selection can hold.
    pages = 17
    key = torch.zeros((pages, 33, 1, 128), device=device).to(torch.float8_e4m3fn)
    scale = torch.full((pages, 34), -1.0, device=device)
    tail = torch.zeros((2, 9, 256), device=device)
    reqs = 1 if one_request else 2
    starts = tensor([0, 8, 9][: reqs + 1], torch.int32)
    offsets = tensor([2, 3][:reqs], torch.int32)
    slots = tensor([-1, 34, -1, -1, -1, -1, -1, -1, -1])
    history = tensor([[0, 1, 2, 3], [9, 10, 11, 12]][:reqs])
    writes = tensor([[0, 1], [9, -1]][:reqs])
    retained = tensor([[6, 7], [8, 8]][:reqs]) if speculative else None
    projection = projected, None, gamma, bias, 1e-6, ape
    caches = key[:, :32], scale[:, :32], tail[:, :8]
    mappings = starts, offsets, slots, history, writes, retained
    keys = pool_ops._update_keys(*caches, speculative, writes.shape[1] if one_request else 0, pairwise_prob_sum=True)
    pool_ops.pool_key_kernel(key.device).compile_many(keys)
    graph, _ = _warm_and_capture(
        pool_ops.prepare_pool_update,
        *projection,
        *caches,
        *mappings,
        None,
        None,
        keys_projected=True,
        pairwise_prob_sum=True,
    )
    tail.zero_()
    tail[0, :2, :128].copy_((3 * bias).expand(2, -1))
    scale.fill_(-1)
    graph.replay()
    expected = 2 * bias
    fp8_scale = expected.abs().max() / 448
    torch.testing.assert_close(scale[1, 2].cpu(), fp8_scale.cpu())
    torch.testing.assert_close(
        key[1, 2, 0].cpu().float(), (expected.cpu() / fp8_scale.cpu()).to(torch.float8_e4m3fn).float()
    )
    assert (scale != -1).sum().item() == 1
    assert torch.equal(tail[0, :2, :128].cpu(), bias.cpu().expand(2, -1))
    assert (tail[:, 8] == 0).all()
    writes.fill_(-1)
    if one_request and not speculative:
        # Two retained rows and two new rows complete the next pool.
        starts[1] = 2
        offsets[0] = 10
        slots[1] = 35
        graph.replay()
        torch.testing.assert_close(scale[1, 3], fp8_scale / 2)
        assert torch.equal(key[1, 3].view(torch.uint8), key[1, 2].view(torch.uint8))

        # The two writes have identical FP8 codes. Their scales place them on opposite sides of top-k.
        other = scale[:, :32] == -1
        caches[0].view(torch.uint8)[other] = key[1, 2].view(torch.uint8).clone()
        caches[1][other] = fp8_scale * 0.75
        query = bias.bfloat16().expand(1, 32, 128).contiguous()
        weights = torch.ones((1, 32), dtype=torch.bfloat16, device=device)
        table = torch.arange(pages, dtype=torch.int32, device=device)[None]
        _warm_selection(pool_ops, (query, caches[0], weights, caches[1]), table)
        selected = pool_ops.pool_key_indexer(
            query, caches[0], weights, caches[1], table, tensor([1]), tensor([2051]), 4, 2048
        )
        tokens = selected[0, 0, :2048].cpu().sort().values
        expected_tokens = torch.arange(2052, dtype=torch.int32)
        assert torch.equal(tokens, torch.cat((expected_tokens[:140], expected_tokens[144:])))
    slots.fill_(-1)
    before_tail = tail.clone()
    scale.fill_(-1)
    graph.replay()
    assert (scale == -1).all() and torch.equal(tail, before_tail)
    if one_request:
        starts[1] = 1
        offsets[0] = 0
        tail[0, 0].zero_()
        writes[0, 0] = 0
        if retained is not None:
            retained[0, 0] = 0
        graph.replay()
        assert (scale == -1).all() and torch.equal(tail[0, 0, :128], bias)
