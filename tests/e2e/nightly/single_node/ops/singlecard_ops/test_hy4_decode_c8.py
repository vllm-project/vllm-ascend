# SPDX-License-Identifier: Apache-2.0
"""C8 Decode and paged IndexPool checks on Ascend 950 with CANN 9.3."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("cann_ops_transformer")

from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.hisparse.c8 import dequantize_c8_rows  # noqa: E402
from vllm_ascend.models.hy_v4_flash.compressed_indexer import (  # noqa: E402
    pack_c8_li_rows,
    prepare_tail,
    select_many_c8,
)
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import attend_compact_c8  # noqa: E402
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_ops import (  # noqa: E402
    copy_pool_keys,
    refresh_pages,
    select_pages,
    select_pool_candidates,
    supports_c8_page_layout,
    write_pages,
    write_pool_scores,
)


@pytest.fixture(autouse=True)
def npu_device():
    if not torch.npu.is_available() or not is_950():
        pytest.skip("Requires Ascend 950 and the HY4 CANN operators")
    torch.npu.set_device(0)
    torch.manual_seed(1024)


@pytest.mark.parametrize(
    "rows,heads,width", [(6, 32, 2048), (24, 32, 2048), (6, 64, 512), (18, 64, 512), (24, 64, 512), (48, 64, 512)]
)
def test_c8_graph_replay_matches_fp32_attention(rows, heads, width):
    query = torch.randn(rows, heads, 576, device="npu", dtype=torch.bfloat16) * 0.1
    latent = torch.randn(rows, width, 512, device="npu", dtype=torch.float32) * 0.1
    rope = torch.randn(rows, width, 64, device="npu", dtype=torch.bfloat16) * 0.1
    scales = torch.pow(
        2.0, torch.ceil(torch.log2(latent.view(rows, width, 4, 128).abs().amax(-1).clamp_min(1e-4) / 448))
    )
    payload = (latent / scales.repeat_interleave(128, -1)).to(torch.float8_e4m3fn)
    packed = torch.cat((payload.view(torch.uint8), rope.view(torch.uint8), scales.contiguous().view(torch.uint8)), -1)
    sink = torch.randn(heads, device="npu", dtype=torch.float32)
    selected = torch.arange(width, device="npu").expand(rows, -1).clone()
    scale = 576**-0.5
    attend_compact_c8(query, packed, selected, sink, scale)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = attend_compact_c8(query, packed, selected, sink, scale)

    # Change live lengths after capture, including an entirely padded row.
    for counts in (
        [width - 3, width - 2, width - 1, width, width - 3, width - 2],
        [0, 1, min(511, width), min(512, width), width, 2],
    ):
        lengths = torch.tensor(counts * (rows // 6), device="npu")
        selected.copy_(torch.arange(width, device="npu").expand(rows, -1))
        selected.masked_fill_(torch.arange(width, device="npu")[None] >= lengths[:, None], -1)
        graph.replay()
        values = dequantize_c8_rows(packed)
        scores = torch.bmm(query.float(), values.transpose(1, 2)) * scale
        scores.masked_fill_(selected[:, None] < 0, -torch.inf)
        probabilities = torch.cat((scores, sink[None, :, None].expand(rows, -1, -1)), -1).softmax(-1)[..., :-1]
        expected = torch.bmm(probabilities, values[..., :512])
        relative_l2 = (actual.float() - expected).norm() / expected.norm()
        assert torch.isfinite(actual).all()
        assert relative_l2 < 0.01
        assert torch.count_nonzero(actual[lengths == 0]) == 0


@pytest.mark.parametrize(
    "batch,queries,causal,length",
    [(2, 6, True, 2112), (8, 6, True, 2112), (24, 6, True, 2112), (8, 6, True, 133120), (1, 2048, False, 2112)],
)
def test_catlass_paged_attention_matches_fp32(monkeypatch, batch, queries, causal, length):
    pytest.importorskip("catlass")
    from vllm_ascend.ops.catlass.hy_v4_flash.sparse_catlass_kernel import paged_sparse_attention

    rows = batch * queries
    pages = length // 64
    table = torch.stack([torch.randperm(pages) for _ in range(batch)]).int()
    latent = (torch.randn(length, 512) * 0.25).to(torch.float8_e4m3fn)
    scales = torch.rand(length, 4) + 0.5
    rope = (torch.randn(length, 64) * 0.25).bfloat16()
    record = torch.cat((latent.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), -1)
    cache = torch.nn.functional.pad(record, (0, 1000 - record.shape[-1])).view(pages, 64, 1, 1000)
    q = (torch.randn(rows, 32, 576) * 0.25).bfloat16()
    lens = torch.full((batch,), length, dtype=torch.int32)
    ids = torch.arange(2048, dtype=torch.int32).repeat(rows, 1)
    if causal:
        lens[::2] = 89
        if batch > 2:
            lens[-1] = 0
        ids[:, ::17] = -1
        ids[:, -1] = length - 1
    sinks = torch.linspace(-1, 2, 32)
    scale = 576**-0.5
    if causal:
        from vllm_ascend.ops.catlass.hy_v4_flash import sparse_catlass_decode

        monkeypatch.setattr(
            sparse_catlass_decode, "get_ascend_config", lambda: SimpleNamespace(enable_sparse_decode_catlass=True)
        )
        # Decode IndexPool emits INT64 token positions, including -1 padding.
        result = sparse_catlass_decode.attend(
            q.npu(),
            cache.view(-1, cache.shape[-1]).npu(),
            table.npu(),
            64,
            ids.long().view(batch, queries, 2048).npu(),
            lens.npu(),
            sinks.npu(),
            scale,
        )
        assert result is not None
        result = result.cpu()
    else:
        result = paged_sparse_attention(
            q.npu(),
            cache.npu(),
            ids.npu(),
            table.npu(),
            lens.npu(),
            sinks.npu(),
            scale,
            queries,
            causal=causal,
            full_history=not causal,
        ).cpu()
    latent = (latent.float() * scales.repeat_interleave(128, -1)).bfloat16().float()
    key = torch.cat((latent, rope.float()), -1)
    for row in {0, queries - 1, rows // 2, rows - 1}:
        request, step = divmod(row, queries)
        visible = int(lens[request]) - (queries - 1 - step if causal else 0)
        selected = ids[row].long()
        selected = selected[(selected >= 0) & (selected < visible)]
        slots = table[request, selected // 64].long() * 64 + selected % 64
        scores = q[row].float() @ key[slots].T * scale
        prob = torch.cat((scores, sinks[:, None]), dim=1).softmax(1)[:, :-1]
        torch.testing.assert_close(result[row].float(), prob @ latent[slots], rtol=0.02, atol=0.002)


@pytest.mark.parametrize("batch", [2, 4, 8])
def test_paged_indexer_replays_short_long_reused_and_updated_pages(batch):
    groups = 65536
    tables = torch.stack([torch.randperm(groups // 16, device="npu").int() for _ in range(batch)])
    cache = torch.zeros(groups * 4, 1000, device="npu", dtype=torch.uint8)
    keys = torch.randn(groups, 128, device="npu", dtype=torch.bfloat16)
    copy_pool_keys(cache, tables[0], keys, 0, 64, 4, write=True)
    pages = torch.zeros(groups // 16, 16, 1, 128, device="npu", dtype=torch.bfloat16)
    query = torch.randn(batch * 6, 16, 128, device="npu", dtype=torch.bfloat16).float()
    weights = torch.rand(batch * 6, 16, device="npu")
    visible = torch.stack([torch.arange(133121 + i, 133127 + i, device="npu") for i in range(batch)])
    for i in range(batch):
        refresh_pages(cache, pages, tables[i], 64, 133127 + i)
    select_pages(query, weights, pages, tables, visible, groups)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = select_pages(query, weights, pages, tables, visible, groups)

    cases = [
        [133121 + i for i in range(batch)],
        [0, 200, 507, 1000, 1500, 2000, -6, 2040][:batch],
        [2043, -6, 2100, 10, 133121, 2044, 4096, 2047][:batch],
    ]
    for starts in cases:
        # Reused physical pages must reflect the incoming request's cache.
        keys.mul_(-0.5)
        copy_pool_keys(cache, tables[0], keys, 0, 64, 4, write=True)
        for i, start in enumerate(starts):
            visible[i].copy_(torch.arange(start, start + 6, device="npu"))
            refresh_pages(cache, pages, tables[i], 64, max(start + 6, 0))
        # Mirror a newly completed group into both packed and derived layouts.
        first = torch.tensor(max(starts[0], 0) // 4, device="npu")
        end = first + 2
        updated = torch.randn(2, 128, device="npu", dtype=torch.bfloat16)
        copy_pool_keys(cache, tables[0], updated, first, 64, 4, write=True, end_group=end)
        write_pages(updated, pages, tables[0], first, end, 64)
        graph.replay()
        for i in range(batch):
            scores = torch.empty((6, groups), device="npu", dtype=torch.float32)
            write_pool_scores(
                query[i * 6 : (i + 1) * 6],
                weights[i * 6 : (i + 1) * 6],
                cache,
                tables[i],
                visible[i],
                64,
                groups,
                4,
                511,
                scores,
            )
            expected = select_pool_candidates(scores, visible[i], groups, 4, 511)
            assert torch.equal(actual[i].sort(-1).values, expected.sort(-1).values)


@pytest.mark.parametrize("batch,queries", [(1, 1), (2, 6), (8, 6), (2, 7)])
def test_lic8_pages_preserve_transferred_keys_across_graph_replays(batch, queries):
    page_size = 64
    groups_per_page = 16
    groups = 2048
    block_count = groups // groups_per_page
    producer = torch.zeros(block_count * page_size, 1000, device="npu", dtype=torch.uint8)
    table = torch.stack([torch.randperm(block_count, device="npu").int() for _ in range(batch)])
    raw_keys = torch.randn(groups, 128, device="npu", dtype=torch.bfloat16)
    encoded_keys, key_scales = pack_c8_li_rows(raw_keys)
    rounded_keys = (encoded_keys.float() * key_scales.unsqueeze(-1)).bfloat16()
    copy_pool_keys(producer, table[0], rounded_keys, 0, page_size, 4, write=True)

    # Simulate the transferred bytes arriving in different physical pages.
    # The derived caches must use the consumer table, leaving transfer bytes alone.
    page_order = torch.randperm(block_count, device="npu")
    cache = producer.view(block_count, page_size, -1)[page_order].flatten(0, 1)
    table = page_order.argsort()[table.long()].int()
    saved = cache.clone()
    shape = (block_count, groups_per_page, 1)
    bf16 = torch.zeros((*shape, 128), device="npu", dtype=torch.bfloat16)
    c8 = torch.zeros((*shape, 128), device="npu", dtype=torch.float8_e4m3fn)
    scales = torch.ones(shape, device="npu", dtype=torch.float32)
    visible = torch.arange(4096 - queries, 4096, device="npu").expand(batch, queries).clone()
    query_values = torch.randn(batch * queries, 16, 128, device="npu", dtype=torch.bfloat16)
    codes, scales_q = pack_c8_li_rows(query_values)
    query = codes.float() * scales_q.unsqueeze(-1)
    weights = torch.rand(batch * queries, 16, device="npu")

    def refresh():
        for request in range(batch):
            refresh_pages(cache, bf16, table[request], page_size, groups * 4)
            refresh_pages(cache, c8, table[request], page_size, groups * 4, scales=scales)

    refresh()
    assert torch.equal(cache, saved)
    assert torch.equal(c8.float() * scales.unsqueeze(-1), bf16.float())

    # Capture both the incremental page update and the scorer. Their tensor
    # addresses stay fixed as the table, lengths, and completed key change.
    first = torch.tensor(1022, device="npu")
    end = first + 1
    new_key = rounded_keys[:1].clone()

    def run_c8():
        copy_pool_keys(cache, table[0], new_key, first, page_size, 4, write=True, end_group=end, c8_pages=(c8, scales))
        return select_pages(query, weights, c8, table, visible, groups, scales=scales)

    run_c8()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run_c8()

    for length in (4096, 2072, 32):
        cache.copy_(saved)
        table.copy_(table.roll(1, 0).roll(3, 1))
        refresh()
        visible.copy_(torch.arange(length - queries, length, device="npu").expand_as(visible))
        if batch > 1:
            visible[-1, queries // 2 :] = -1
        first.fill_((length - 2) // 4)
        end.copy_(first + 1)
        new_key.mul_(-0.5)
        write_pages(new_key, bf16, table[0], first, end, page_size)
        graph.replay()
        assert torch.equal(c8.float() * scales.unsqueeze(-1), bf16.float())
        expected = select_pages(query, weights, bf16, table, visible, groups)
        eager = select_pages(query, weights, c8, table, visible, groups, scales=scales)
        assert torch.equal(actual, eager)
        if length != 4096:
            assert torch.equal(actual, expected)
            continue
        # At close cutoffs, CANN QLI ranks BF16-rounded scores while the
        # unquantized LI ranks FP32 scores. Measure candidate agreement.
        for a, b in zip(actual.cpu().view(-1, 2048), expected.cpu().view(-1, 2048), strict=True):
            a_set, b_set = set(a.tolist()) - {-1}, set(b.tolist()) - {-1}
            assert len(a_set) == len(b_set)
            assert len(a_set & b_set) >= 0.99 * len(b_set)


def test_lic8_topk_matches_bf16_with_a_separated_cutoff():
    page_size = 64
    groups = 1024
    n_pages = groups // 16
    table = torch.randperm(n_pages, device="npu", dtype=torch.int32).unsqueeze(0)
    cache = torch.zeros(groups * 4, 1000, device="npu", dtype=torch.uint8)
    keys = torch.zeros(groups, 128, device="npu", dtype=torch.bfloat16)
    keys[torch.randperm(groups - 1, device="npu")[:511], 0] = 1
    copy_pool_keys(cache, table[0], keys, 0, page_size, 4, write=True)
    shape = (n_pages, 16, 1)
    bf16 = torch.zeros((*shape, 128), device="npu", dtype=torch.bfloat16)
    c8 = torch.zeros((*shape, 128), device="npu", dtype=torch.float8_e4m3fn)
    scales = torch.ones(shape, device="npu", dtype=torch.float32)
    refresh_pages(cache, bf16, table[0], page_size, groups * 4)
    refresh_pages(cache, c8, table[0], page_size, groups * 4, scales=scales)
    query = torch.zeros((1, 16, 128), device="npu", dtype=torch.bfloat16)
    query[:, 0, 0] = 1
    weights = torch.ones((1, 16), device="npu", dtype=torch.float32)
    visible = torch.tensor([[groups * 4 - 1]], device="npu")
    expected = select_pages(query, weights, bf16, table, visible, groups)
    actual = select_pages(query, weights, c8, table, visible, groups, scales=scales)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("rows", [0, 17, 3072, 98304])
@pytest.mark.parametrize("per_request", [False, True])
def test_gather_paged_field_matches_dense_rows(rows, per_request):
    from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention
    from vllm_ascend.ops.triton.hy_v4_flash.cache import cache_slots

    cache = torch.randint(256, (2048, 1000), dtype=torch.uint8, device="npu")
    shape = (2, rows // 2) if per_request else (rows,)
    positions = torch.randint(2048, shape, dtype=torch.int64, device="npu")
    table = torch.randperm(32, dtype=torch.int32, device="npu")
    if per_request:
        table = torch.stack((table, table.roll(1)))
    slots = cache_slots(table, 64, positions)
    dense = cache.index_select(0, slots.flatten())
    for start, end in ((0, 656), (656, 912), (912, 1000)):
        expected = dense[:, start:end].reshape(*shape, end - start)
        actual = AscendHYV4FlashAttention._gather(cache, table, 64, positions, slice(start, end))
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("ratio,budget,heads", [(2, 127, 16), (8, 31, 32), (16, 15, 16)])
def test_lic8_configured_geometry_with_bf16_main_cache(ratio, budget, heads):
    page_size, queries = max(64, ratio * 16), 7
    if ratio > 4:
        assert not supports_c8_page_layout(64, ratio)
    assert supports_c8_page_layout(page_size, ratio)
    groups_per_page = page_size // ratio
    blocks = 32
    groups = blocks * groups_per_page
    table = torch.randperm(blocks, device="npu", dtype=torch.int32).unsqueeze(0)
    cache = torch.zeros(blocks * page_size, 768, device="npu", dtype=torch.bfloat16)
    keys = torch.zeros(groups, 128, device="npu", dtype=torch.bfloat16)
    keys[:, 0] = torch.arange(groups, device="npu") % 16
    copy_pool_keys(cache, table[0], keys, 0, page_size, ratio, write=True)
    saved = cache.clone()
    shape = (blocks, groups_per_page, 1)
    pages = torch.zeros((*shape, 128), device="npu", dtype=torch.float8_e4m3fn)
    scales = torch.ones(shape, device="npu", dtype=torch.float32)
    refresh_pages(cache, pages, table[0], page_size, groups * ratio, scales=scales, ratio=ratio)
    logical_keys = (pages.float() * scales.unsqueeze(-1))[table[0].long()].reshape_as(keys)
    assert torch.equal(logical_keys, keys.float())
    assert torch.equal(cache, saved)

    visible = torch.tensor([[399, 400, 401, 402, 403, 404, -1]], device="npu")
    query = torch.zeros(queries, heads, 128, device="npu")
    query[..., 0] = 1
    weights = torch.ones(queries, heads, device="npu")

    def select():
        return select_pages(query, weights, pages, table, visible, groups, scales=scales, ratio=ratio, budget=budget)

    select()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = select()
    for start in (399, 403, 513):
        visible[0, :6].copy_(torch.arange(start, start + 6, device="npu"))
        graph.replay()
        expected = select()
        assert torch.equal(actual, expected)
        assert (actual[0, -1] == -1).all()
        for position, row in zip(range(start, start + 6), actual[0, :6].cpu().tolist(), strict=True):
            first = position // ratio * ratio
            assert row[-ratio:] == [token if token <= position else -1 for token in range(first, first + ratio)]
            history = row[:-ratio]
            assert len(set(history)) == budget * ratio
            assert all(0 <= token < first for token in history)


@pytest.mark.parametrize("rows", [16, 64, 128, 256, 512])
@pytest.mark.parametrize("ratio,budget", [(4, 511), (2, 127)])
def test_prefill_indexer_uses_configured_group_geometry(rows, ratio, budget):
    first = 4097
    pool = torch.zeros((first + rows) // ratio, 128, device="npu", dtype=torch.bfloat16)
    pool[:, 0] = torch.arange(pool.shape[0], device="npu") % 16
    query = torch.zeros(rows, 16, 128, device="npu", dtype=torch.bfloat16)
    query[..., 0] = 1
    weights = torch.ones(rows, 16, device="npu")
    positions = torch.arange(first, first + rows, dtype=torch.int64, device="npu")
    tail = prepare_tail(positions, ratio)
    selected = select_many_c8(query, weights, pack_c8_li_rows(pool), first + 16, tail=tail, ratio=ratio, budget=budget)
    assert selected.shape == (rows, (budget + 1) * ratio)
    assert torch.equal(selected[:, -ratio:], tail)
    history = selected[:, :-ratio]
    assert ((history >= 0) & (history < (positions // ratio * ratio)[:, None])).all()
