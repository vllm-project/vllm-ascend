# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as pack_c8_queries_ops
from vllm_ascend.ops.triton.hy_v4_flash import indexpool_cache as pool_cache_ops
from vllm_ascend.ops.triton.hy_v4_flash import select_indexpool as select_indexpool_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@torch.inference_mode()
def test_bf16_paged_b1_keeps_shared_page_tail_write_order_in_graph():
    groups, block_size, ratio, used = 1024, 64, 4, 1023
    cache = torch.zeros(groups * ratio, 1000, dtype=torch.uint8, device="npu")
    table = torch.arange(groups // 16, dtype=torch.int32, device="npu")
    pages = torch.zeros(groups // 16, 16, 1, 128, dtype=torch.bfloat16, device="npu")
    first, end = torch.tensor(0, device="npu"), torch.tensor(groups, device="npu")
    keys = torch.randn(groups, 128, device="npu")
    pool_cache_ops.copy_pool_keys(cache, table, keys, first, block_size, ratio, write=True, end_group=end)
    pool_cache_ops.refresh_pages(cache, pages, table, block_size, groups * ratio)
    first.fill_(groups - 3)
    end.fill_(used)
    updates = [torch.randn(2, 128, device="npu") for _ in range(2)]
    query = torch.randn(6, 16, 128, device="npu").bfloat16()
    weights = torch.rand(6, 16, device="npu")
    visible = torch.arange(used * ratio - 4, used * ratio + 2, device="npu")
    pools = [torch.empty(groups, 128, dtype=torch.bfloat16, device="npu") for _ in range(2)]

    def sequence():
        outputs = []
        # Both requests deliberately overwrite the same physical tail page.
        # Each request must score before the following request's page write.
        for update, pool in zip(updates, pools):
            pool_cache_ops.copy_pool_keys(cache, table, update, first, block_size, ratio, write=True, end_group=end)
            pool_cache_ops.write_pages(update, pages, table, first, end, block_size)
            pool_cache_ops.copy_pool_keys(cache, table, pool, 0, block_size, ratio, write=False, end_group=end)
            original = attention_ops.native_indexpool_select(query, weights, pool, visible, fuse_postprocess=True)
            paged = attention_ops.native_indexpool_select(
                query, weights, pages, visible, fuse_postprocess=True, block_table=table, max_groups=groups
            )
            outputs.append((original, paged))
        return outputs

    for original, paged in sequence():
        torch.testing.assert_close(paged, original, rtol=0, atol=0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = sequence()
    for _ in range(2):
        updates[0].add_(0.125)
        updates[1].sub_(0.25)
        graph.replay()
        for original, paged in outputs:
            torch.testing.assert_close(paged, original, rtol=0, atol=0)
        torch.testing.assert_close(pages.flatten(0, 2)[:used], pools[-1][:used], rtol=0, atol=0)


@pytest.mark.parametrize(
    "groups,style,visibility",
    [
        (640, "random", "long"),
        (1024, "near_tie", "long"),
        (33312, "duplicate", "long"),
        (65536, "zero_weights", "long"),
        (1024, "random", "padded_tail"),
        (640, "random", "short"),
        (640, "random", "inactive"),
        (1024, "near_tie", "mixed"),
    ],
)
@torch.inference_mode()
def test_bf16_paged_b1_selection_matches_contiguous_with_changed_input_graph(groups, style, visibility):
    generator = torch.Generator().manual_seed(1216)
    used = {"short": 128, "inactive": 0, "mixed": 512}.get(visibility, groups - 16)
    keys = torch.randn(groups, 128, generator=generator).bfloat16()
    if style == "near_tie":
        keys = (1 + keys.float() / 1024).bfloat16()
    elif style == "duplicate":
        keys = keys[:4].repeat(groups // 4, 1)
    pool_cpu = keys.clone()
    pool_cpu[used:].zero_()
    table_cpu = torch.arange(groups // 16, dtype=torch.int32).flip(0).contiguous()
    pages_cpu = torch.empty(groups // 16, 16, 1, 128, dtype=torch.bfloat16)
    # Invalid cached rows deliberately differ from the zero-padded snapshot.
    # Correct length and causal masking must exclude these stale rows.
    keys[used:].fill_(1000)
    pages_cpu[table_cpu.long()] = keys.reshape(-1, 16, 1, 128)
    visible_cpu = torch.arange(used * 4 - 3, used * 4 + 3)
    if visibility == "padded_tail":
        visible_cpu[-2:] = -1
    elif visibility == "short":
        visible_cpu = torch.arange(509, 515)
    elif visibility == "inactive":
        visible_cpu.fill_(-1)
    elif visibility == "mixed":
        visible_cpu = torch.tensor([2043, 2044, 2047, 2048, 2050, -1])
    query = torch.randn(6, 16, 128, generator=generator).bfloat16().to("npu")
    weights = torch.rand(6, 16, generator=generator).to("npu")
    if style == "zero_weights":
        weights.zero_()
    pool, pages, table, visible = [value.to("npu") for value in (pool_cpu, pages_cpu, table_cpu, visible_cpu)]

    def select(paged):
        options = {"block_table": table, "max_groups": groups} if paged else {}
        selected = attention_ops.native_indexpool_select(
            query, weights, pages if paged else pool, visible, fuse_postprocess=True, **options
        )
        dense = torch.arange(2048, device="npu").expand_as(selected)
        dense = dense.masked_fill(dense > visible[:, None], -1)
        return torch.where((visible // 4 > 511)[:, None], selected, dense)

    torch.testing.assert_close(select(True), select(False), rtol=0, atol=0)
    graphs, outputs = [], []
    for paged in (False, True):
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = select(paged)
        graphs.append(graph)
        outputs.append(output)
    for replay in range(2):
        query.add_(0.125)
        table_cpu = table_cpu.flip(0).contiguous()
        pages_cpu[table_cpu.long()] = keys.reshape(-1, 16, 1, 128)
        table.copy_(table_cpu.to("npu"))
        pages.copy_(pages_cpu.to("npu"))
        visible.copy_(visible_cpu.to("npu") if replay == 0 else torch.full_like(visible, -1))
        for graph in graphs:
            graph.replay()
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)


@pytest.mark.parametrize(
    "groups,dtype",
    [
        (17, torch.float32),
        (65, torch.bfloat16),
        (513, torch.bfloat16),
        (1023, torch.bfloat16),
        (1024, torch.bfloat16),
        (1025, torch.float32),
        (33300, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_indexpool_copy_keeps_padding_and_changed_table_graph(groups, dtype):
    block_size, ratio, width, row_width, first = 128, 4, 128, 500, 5
    pages = (first + groups + block_size // ratio - 1) // (block_size // ratio) + 1
    table_cpu = torch.arange(pages, dtype=torch.int32).flip(0).contiguous()
    cache_cpu = torch.randint(-1024, 1024, (pages * block_size, row_width)).bfloat16()
    cache, table = cache_cpu.to("npu"), table_cpu.to("npu")
    start = torch.tensor(first, device="npu")
    end = torch.tensor(first + groups - 1, device="npu")
    destination = torch.full((groups + 2, width), 123.0, dtype=dtype, device="npu")

    def copy():
        pool_cache_ops.copy_pool_keys(
            cache.view(torch.uint8), table, destination[1:-1], start, block_size, ratio, write=False, end_group=end
        )

    copy()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        copy()
    for used in (first + groups - 1, 0, first + groups):
        end.fill_(used)
        table_cpu = table_cpu.flip(0).contiguous()
        table.copy_(table_cpu.to("npu"))
        cache_cpu.add_(1)
        cache.copy_(cache_cpu.to("npu"))
        graph.replay()
        token = (torch.arange(groups) + first) * ratio
        slot = table_cpu.long()[token // block_size] * block_size + token % block_size
        lane = torch.arange(width)
        address = (
            (slot[:, None] + lane[None] // (width // ratio)) * row_width
            + row_width
            - width // ratio
            + lane[None] % (width // ratio)
        )
        expected = cache_cpu.flatten()[address].masked_fill((token // ratio >= used)[:, None], 0).to(dtype)
        actual = destination.cpu()
        assert torch.equal(actual[1:-1].view(torch.uint8), expected.view(torch.uint8))
        assert torch.all(actual[[0, -1]] == 123.0)
        assert torch.equal(cache.cpu(), cache_cpu)


@pytest.mark.parametrize("batch,quantized", [(1, False), (1, True), (16, False), (16, True), (32, False), (32, True)])
@torch.inference_mode()
def test_cann_indexpool_keeps_request_topk_and_partial_group(batch, quantized):
    queries, heads, width, groups, page, budget, ratio = 6, 16, 128, 640, 16, 511, 4
    ranks = (torch.arange(groups)[None] + 17 * torch.arange(batch)[:, None]).remainder(groups)
    # Adjacent ranks remain distinct after BF16/FP8 rounding, avoiding a tie
    # oracle that would incorrectly require one particular valid TopK order.
    keys = (1.125 ** ranks.float()).bfloat16()[..., None].expand(-1, -1, width).contiguous()
    table = torch.arange(batch * (groups // page), dtype=torch.int32).reshape(batch, -1).flip(1).contiguous()
    pages = torch.empty(batch * groups // page, page, 1, width, dtype=torch.bfloat16, device="npu")
    pages[table.flatten().long().to("npu")] = keys.reshape(-1, page, 1, width).to("npu")
    scales = None
    if quantized:
        codes, scales = pack_c8_queries_ops.pack_c8_queries(pages)
        pages, scales = codes, scales.reshape(-1, page, 1)
    end = torch.tensor([min((511 + i % 3 * 64) * ratio + 2, groups * ratio - 1) for i in range(batch)])
    visible = end[:, None] - torch.arange(queries - 1, -1, -1)
    visible[0, 0] = -1
    query = torch.full((batch * queries, heads, width), 1 / width, dtype=torch.bfloat16, device="npu")
    weights = torch.ones(batch, queries, heads, device="npu")
    expected = torch.full((batch, queries, (budget + 1) * ratio), -1, dtype=torch.int64)
    for request in range(batch):
        for row in range(queries):
            position = int(visible[request, row])
            cutoff = position // ratio
            if cutoff <= budget:
                length = max(0, position + 1)
                expected[request, row, :length] = torch.arange(length)
            else:
                chosen = ranks[request, :cutoff].argsort()[-budget:].sort().values
                expected[request, row, : budget * ratio] = (chosen[:, None] * ratio + torch.arange(ratio)).flatten()
                tail = cutoff * ratio + torch.arange(ratio)
                expected[request, row, budget * ratio :] = tail.masked_fill(tail > position, -1)
    table, visible = table.to("npu"), visible.to("npu")
    if quantized:
        actual = select_indexpool_ops.select_pages(query, weights, pages, table, visible, groups, scales=scales)
    else:
        # The BF16 accuracy policy calls CANN one request at a time.
        actual = torch.cat(
            [
                select_indexpool_ops.select_pages(
                    query.reshape(batch, queries, heads, width)[request],
                    weights[request : request + 1],
                    pages,
                    table[request : request + 1],
                    visible[request : request + 1],
                    groups,
                )
                for request in range(batch)
            ]
        )
    assert torch.equal(actual.cpu(), expected)


@torch.inference_mode()
def test_graph_replay_seeds_only_imported_history_before_decode_tail():
    cache = torch.zeros(256, 1000, dtype=torch.uint8, device="npu")
    pages = torch.full((4, 16, 1, 128), -1, dtype=torch.bfloat16, device="npu")
    table = torch.tensor([[3, 0], [1, 2], [0, 0]], dtype=torch.int32, device="npu")
    keys = torch.arange(1, 33).view(-1, 1).repeat(1, 128).float().npu()
    for row in range(2):
        pool_cache_ops.copy_pool_keys(cache, table[row], keys, 0, 64, 4, write=True)
    flags = torch.tensor([1, 0, 1], dtype=torch.int32, device="npu")
    lengths = torch.tensor([85, 102, 0], dtype=torch.int64, device="npu")

    def seed():
        pool_cache_ops.seed_history(cache, pages, table, lengths, flags, 64, 6, 4)

    seed()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        seed()
    for incoming, groups in enumerate((19, 24)):
        pages.fill_(-1)
        flags[:2].copy_(torch.tensor([1 - incoming, incoming], dtype=torch.int32))
        graph.replay()
        for row in range(2):
            actual = pages.cpu()[table[row].cpu().long()].reshape(32, 128)
            expected = torch.full_like(actual, -1)
            if row == incoming:
                expected[:groups] = keys.cpu()[:groups]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,block_size", [(2, 64), (4, 128), (8, 64), (8, 128), (9, 64), (16, 128), (32, 128)])
@torch.inference_mode()
def test_c8_batched_tail_matches_ordered_writes_on_graph_replay(batch, block_size):
    """Shared physical groups must have the same last writer in both caches."""
    page = block_size // 4
    table = torch.zeros(batch, 3, dtype=torch.int32, device="npu")[:, :2]
    keys = torch.randn(batch, 2, 128, device="npu")
    first = torch.full((batch,), page - 1, dtype=torch.long, device="npu")
    end = first + 2
    cache = torch.zeros(2 * batch * block_size, 1000, dtype=torch.uint8, device="npu")
    pages = torch.zeros(2 * batch, page, 1, 128, dtype=torch.float8_e4m3fn, device="npu")
    scales = torch.ones(2 * batch, page, 1, device="npu")

    def update():
        pool_cache_ops.write_c8_tail(cache, pages, scales, table, keys, first, end, block_size)

    update()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        update()
    for offset in (0, 1):
        ids = torch.arange(2 * batch, dtype=torch.int32).view(batch, 2).roll(offset, 0)
        ids[::2, 0] = ids[0, 0].item()
        ids[1::2, 1] = ids[1, 1].item()
        table.copy_(ids)
        keys.normal_()
        end.copy_(first + 2 - torch.arange(batch, device="npu") % 3)
        cache.zero_()
        pages.view(torch.uint8).zero_()
        scales.fill_(1)
        ref_cache, ref_pages, ref_scales = cache.clone(), pages.clone(), scales.clone()
        for i in range(batch):
            pool_cache_ops.copy_pool_keys(
                ref_cache,
                table[i],
                keys[i],
                first[i],
                block_size,
                4,
                write=True,
                end_group=end[i],
                c8_pages=(ref_pages, ref_scales),
            )
        graph.replay()
        assert torch.equal(cache.cpu(), ref_cache.cpu())
        assert torch.equal(pages.view(torch.uint8).cpu(), ref_pages.view(torch.uint8).cpu())
        assert torch.equal(scales.cpu(), ref_scales.cpu())


@pytest.mark.parametrize("batch,block", [(9, 64), (16, 128), (32, 128)])
@torch.inference_mode()
def test_batched_pool_graph_matches_b1_and_stable_ties(batch, block):
    from vllm_ascend.ops.triton.hy_v4_flash.indexpool_scores import select_batched_pool

    groups = 2112
    page = block // 4
    rng = torch.Generator().manual_seed(78)
    keys = torch.randn(batch * groups, 128, generator=rng).bfloat16()
    cache = torch.zeros(batch * groups * 4, 500, dtype=torch.bfloat16)
    cache[:, -32:] = keys.view(-1, 32)
    cache = cache.view(torch.uint8).npu()
    ids = torch.randperm(batch * groups // page, generator=rng).int().view(batch, -1)
    table = ids.npu()
    q = torch.randn(batch * 6, 16, 128, generator=rng).bfloat16().npu()
    weights = torch.rand(batch * 6, 16, generator=rng).npu()
    pos = torch.arange(batch)[:, None] + torch.arange(6) + 8200
    pos[0] = -1
    pos[1] = torch.arange(2044, 2050)
    visible = pos.npu()

    def run():
        return select_batched_pool(q, weights, cache, table, visible, block, groups)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run()
    for tied in (False, True):
        if tied:
            weights.zero_()
            pos[2, -2:] = -1
            visible.copy_(pos)
            ids = ids.flip(1)
            table.copy_(ids)
        graph.replay()
        result = actual.cpu()
        for i in range(batch):
            dense = torch.arange(2048).expand(6, -1)
            dense = dense.masked_fill(dense > pos[i, :, None], -1)
            if tied:
                tail = pos[i, :, None] // 4 * 4 + torch.arange(4)
                sparse = torch.cat((dense[:, :2044], tail.masked_fill(tail > pos[i, :, None], -1)), 1)
            else:
                pool = keys.view(-1, page, 128)[ids[i].long()].reshape(groups, 128).npu()
                rows = slice(i * 6, i * 6 + 6)
                sparse = attention_ops.native_indexpool_select(
                    q[rows], weights[rows], pool, visible[i], fuse_postprocess=True
                ).cpu()
            expected = torch.where((pos[i] // 4 > 511)[:, None], sparse, dense)
            torch.testing.assert_close(result[i], expected, rtol=0, atol=0)


@pytest.mark.parametrize("block", [64, 128])
def test_read_c8_tail_cross_page(block):
    cache = torch.randint(-10000, 10000, (3 * block, 250), dtype=torch.int32)
    table = torch.tensor([[2, 0], [1, 2], [-1, -1]], dtype=torch.int32)
    first = torch.full((3,), block // 4 - 1)
    end = first + torch.tensor([2, 1, 0])
    keys, coords = pool_cache_ops.read_c8_tail(
        cache.view(torch.uint8).npu(), table.npu(), first.npu(), end.npu(), block, 656, 2
    )
    rows = torch.cat((cache[-4:], cache[:4], cache[2 * block - 4 : 2 * block], torch.zeros_like(cache[:12])))
    assert torch.equal(keys.cpu().view(torch.int32), rows[:, 164:228])
    assert torch.equal(coords.T.contiguous().cpu().view(torch.int32), rows[:, 228:234])


@torch.inference_mode()
def test_c8_graph_seed_refreshes_codes_and_scales_only_on_admission():
    cache = torch.zeros(4 * 128, 1000, device="npu", dtype=torch.uint8)
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="npu")
    for row in range(2):
        keys = torch.randn(64, 128, device="npu") * (row + 1)
        pool_cache_ops.copy_pool_keys(cache, table[row], keys, 0, 128, 4, write=True)
    pages = torch.zeros(4, 32, 1, 128, dtype=torch.float8_e4m3fn, device="npu")
    scales = torch.ones(4, 32, 1, device="npu")
    flags = torch.tensor([1, 0], dtype=torch.int32, device="npu")
    lengths = torch.tensor([151, 242], dtype=torch.int64, device="npu")

    def seed():
        pool_cache_ops.seed_history(cache, pages, table, lengths, flags, 128, 6, 4, scales=scales)

    seed()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        seed()
    for i, length in enumerate((151, 242)):
        flags.copy_(torch.tensor([1 - i, i], dtype=torch.int32))
        pages.view(torch.uint8).zero_()
        scales.fill_(1)
        expected, reference = pages.clone(), scales.clone()
        pool_cache_ops.refresh_pages(cache, expected, table[i], 128, length - 6, scales=reference)
        graph.replay()
        assert torch.equal(pages.view(torch.uint8).cpu(), expected.view(torch.uint8).cpu())
        assert torch.equal(scales.cpu(), reference.cpu())


@pytest.mark.parametrize("batch,block", [(2, 64), (4, 128), (8, 64), (8, 128), (16, 128), (32, 128)])
@torch.inference_mode()
def test_c8_fused_history_tail_replay(batch, block):
    """Replay changed lengths, refresh masks and strided shared tables against separate launches."""
    ids = torch.arange(batch * 4, dtype=torch.int32).view(batch, 4)
    ids[:, 0] = 0
    tables = ids.npu()[:, :3]
    cache = torch.randn(batch * 4 * block, 500, dtype=torch.bfloat16).view(torch.uint8).npu()
    pages = torch.zeros(batch * 4, block // 4, 1, 128, dtype=torch.float8_e4m3fn, device="npu")
    scales = torch.ones(batch * 4, block // 4, 1, device="npu")
    lengths = torch.zeros(batch, dtype=torch.int32, device="npu")
    flags = torch.zeros_like(lengths)
    first, end = torch.empty_like(lengths), torch.empty_like(lengths)

    def fused():
        return pool_cache_ops.read_c8_tail(
            cache, tables, first, end, block, 656, 2, lengths=lengths, flags=flags, pages=pages, scales=scales
        )

    fused()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        raw, coords = fused()
    for step in range(3):
        offsets = torch.arange(batch, dtype=torch.int32)
        lengths.copy_(torch.where(offsets == step, 0, 2 * block + 3 + offsets % 5))
        flags.copy_((offsets + step) % 2 if step else torch.zeros_like(offsets))
        tables.copy_(ids.roll(step, 0)[:, :3])
        pages.view(torch.uint8).zero_()
        scales.fill_(1)
        ref_pages, ref_scales = pages.clone(), scales.clone()
        start = (lengths - 6).clamp_min(0) // 4
        stop = lengths // 4
        pool_cache_ops.seed_history(cache, ref_pages, tables, lengths, flags, block, 6, 4, scales=ref_scales)
        expected, positions = pool_cache_ops.read_c8_tail(cache, tables, start, stop, block, 656, 2)
        graph.replay()
        for actual, ref in (
            (first, start),
            (end, stop),
            (raw, expected),
            (coords, positions),
            (pages, ref_pages),
            (scales, ref_scales),
        ):
            assert torch.equal(actual.contiguous().view(torch.uint8).cpu(), ref.contiguous().view(torch.uint8).cpu())


@torch.inference_mode()
def test_b8_fused_c8_update_matches_sequential_topk():
    """Check selection after a mixture of shared history, new tails and warm requests."""
    from vllm_ascend.ops.triton.hy_v4_flash import pool_norm

    batch, block, blocks = 8, 128, 20
    table = torch.arange(batch * blocks, dtype=torch.int32).reshape(batch, blocks)
    table[:, :4] = table[0, :4].clone()
    table = table.npu()
    cache = torch.randn(batch * blocks * block, 500, dtype=torch.bfloat16).view(torch.uint8).npu()
    pages = torch.zeros(batch * blocks, block // 4, 1, 128, dtype=torch.float8_e4m3fn, device="npu")
    scales = torch.ones(batch * blocks, block // 4, 1, device="npu")
    lengths = torch.arange(2304, 2304 + batch, dtype=torch.int64, device="npu")
    flags = torch.ones(batch, dtype=torch.int32, device="npu")
    projection = torch.randn(256, 128, device="npu")
    ape = torch.randn(4, 128, device="npu")
    gamma = torch.ones(128, device="npu")
    query = torch.randn(batch * 6, 16, 128, dtype=torch.bfloat16, device="npu")
    weights = torch.randn(batch, 6, 16, device="npu")
    visible = lengths[:, None] - 6 + torch.arange(6, device="npu")

    def encode(raw):
        return pool_norm.pool_norm(raw.reshape(-1, 4, 128), projection, ape, gamma, 1e-6).reshape(batch, 2, 128)

    def select(data, scale):
        return select_indexpool_ops.select_pages(
            query, weights, data, table, visible, blocks * block // 4, scales=scale
        )

    ref_cache, ref_pages, ref_scales = cache.clone(), pages.clone(), scales.clone()
    first, end = (lengths - 6) // 4, lengths // 4
    pool_cache_ops.seed_history(ref_cache, ref_pages, table, lengths, flags, block, 6, 4, scales=ref_scales)
    history = first[:, None] * 4 + torch.arange(8, device="npu")
    history.masked_fill_(history >= end[:, None] * 4, 0)
    slots = table.long().gather(1, history // block) * block + history % block
    ref_keys = encode(ref_cache.index_select(0, slots.flatten())[:, 656:912].contiguous().view(torch.bfloat16))
    for i in range(batch):
        pool_cache_ops.copy_pool_keys(
            ref_cache,
            table[i],
            ref_keys[i],
            first[i],
            block,
            4,
            write=True,
            end_group=end[i],
            c8_pages=(ref_pages, ref_scales),
        )
    start, stop = torch.empty_like(lengths), torch.empty_like(lengths)
    raw, _ = pool_cache_ops.read_c8_tail(
        cache, table, start, stop, block, 656, 2, lengths=lengths, flags=flags, pages=pages, scales=scales
    )
    pool_cache_ops.write_c8_tail(cache, pages, scales, table, encode(raw), start, stop, block)
    assert torch.equal(cache.cpu(), ref_cache.cpu())
    assert torch.equal(pages.view(torch.uint8).cpu(), ref_pages.view(torch.uint8).cpu())
    assert torch.equal(scales.cpu(), ref_scales.cpu())
    assert torch.equal(select(pages, scales).cpu(), select(ref_pages, ref_scales).cpu())
