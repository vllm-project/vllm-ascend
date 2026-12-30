# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree device checks with the Ascend 950 FP8 indexer. No model download."""

from types import SimpleNamespace

import pytest
import torch

from tests.glm_tree_utils import WIDTH, make_index_plan
from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig
from vllm_ascend.attention.tree_attention.dsa_layout import (
    PAGE,
    TREE_WIDTHS,
    TreeSFARows,
    index_rows,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.spec_decode.tree.dsa_tree import fill_index_plan, short_tree_topk_, stage_index_keys_
from vllm_ascend.ops.triton.spec_decode.tree.target_sample import merge_vocab_winners, tree_target_sample
from vllm_ascend.utils import enable_custom_op
from vllm_ascend.worker.v2.model_states.tree_dsa import TreeTopKSelector

_CACHE_CHUNK_PAGES = 64


def _pages_per_request(cases):
    longest = max(start + width for widths, starts in cases for width, start in zip(widths, starts, strict=True))
    return (longest + PAGE - 1) // PAGE


def _page_chunks(pages):
    # The slot ID is int32. The paged kernels multiply it by the record
    # stride in int64, so independent long sequences can span more than 2 GiB.
    if pages * PAGE > 2**31:
        raise ValueError("The test requires physical KV slot IDs to fit in int32")
    return (slice(start, min(start + _CACHE_CHUNK_PAGES, pages)) for start in range(0, pages, _CACHE_CHUNK_PAGES))


def _visibility(width, batch):
    visible = torch.eye(width - 1, dtype=torch.bool).repeat(batch, 1, 1)
    # Use both branches with a skipped sibling and full-depth chains.
    visible[::2, -1, 1] = True
    if batch == 1:
        return torch.ones_like(visible).tril()
    visible[1::2] = torch.ones_like(visible[1::2]).tril()
    return visible


def _expected_path(width, batch, owner, node):
    if node <= 0:
        return [0]
    if owner % 2 or batch == 1:
        return list(range(node + 1))
    return [0, 2, node] if node == width - 1 else [0, node]


@torch.inference_mode()
def test_tree_target_sample_shards_and_positions():
    torch.npu.set_device(0)
    torch.manual_seed(321)
    # 154880 / 8. Odd shard boundaries must not reset the RNG counter.
    shard = 19360
    device = torch.device("npu")
    mapping = torch.tensor([2, 0, 0, 1, 1, 0, 2, 3], device=device, dtype=torch.int32)
    seeds = torch.tensor([17, 42, 19, 42], device=device, dtype=torch.int64)
    temp = torch.tensor([0.5, 0.5, 0.0, 0.5], device=device)
    positions = torch.tensor([38, 39, 39, 39, 40, 40, 40, 39], device=device, dtype=torch.int64)
    logits = torch.randn(1, 8 * shard).bfloat16().expand(len(mapping), -1).contiguous().to(device)
    full = tree_target_sample(logits, mapping, positions, temp, seeds, first_token=0)
    local = [
        tree_target_sample(x, mapping, positions, temp, seeds, first_token=rank * shard)
        for rank, x in enumerate(logits.chunk(8, dim=1))
    ]
    winners = merge_vocab_winners(torch.stack(local))
    target = full[:, 1].long().cpu()
    assert torch.equal(winners.cpu(), target)
    assert torch.isfinite(full).all()
    ties = torch.tensor([[[7.0, 77.0]], [[7.0, 3.0]]], device=device)
    assert merge_vocab_winners(ties).cpu().tolist() == [3]
    assert target[0] == target[6] == logits[0].float().cpu().argmax()
    assert torch.equal(full[1], full[2])
    assert torch.equal(full[3], full[7])
    assert not torch.equal(full[1], full[3])
    assert not torch.equal(full[3], full[4])
    # Reordering request slots preserves each target draw.
    order = torch.arange(7, -1, -1, device=device)
    reordered = tree_target_sample(logits, mapping[order], positions[order], temp, seeds, first_token=0)
    torch.testing.assert_close(reordered, full[order], rtol=0, atol=0)


@torch.inference_mode()
def test_tree_target_sample_probability():
    torch.npu.set_device(0)
    # At temperature 0.5, a gap of log(3) / 2 gives token 1 probability 3/4.
    device = torch.device("npu")
    n = 4096
    logits = torch.tensor([0.0, 0.5493061443340549], device=device).expand(n, 2).contiguous()
    slots = torch.zeros(n, dtype=torch.int32, device=device)
    positions = torch.arange(n, dtype=torch.int64, device=device)
    seeds = torch.tensor([17], dtype=torch.int64, device=device)
    temp = torch.tensor([0.5], device=device)
    samples = tree_target_sample(logits, slots, positions, temp, seeds, first_token=0)
    assert 0.71 < float(samples[:, 1].cpu().mean()) < 0.79


@pytest.mark.parametrize(
    ("width", "prefix_pairs"),
    [
        (4, ((127,) * 8, (128, 4095, 16380, 512, 255, 1919, 112, 4096))),
        (8, ((127,) * 4, (128, 4095, 16376, 512))),
        (16, None),
        (32, ((127,), (16352,))),
        (64, ((127, 2047), (8191, 16320))),
    ],
)
def test_dsa_tree_path_isolation(width, prefix_pairs):
    run_dsa_tree_path_isolation(width, prefix_pairs)


@torch.inference_mode()
def run_dsa_tree_path_isolation(width, prefix_pairs=None):
    """Check QLI visibility and input bytes over fixed-batch graph replays."""
    torch.npu.set_device(0)
    torch.manual_seed(19)
    device = torch.device("npu")
    if prefix_pairs is None:
        prefix_pairs = ((127, 2047), (2048, 3070), (4095, 121), (8191, 16384 - width))
    batch = len(prefix_pairs[0])
    live_widths = (width,) * batch
    tokens = batch * width
    pages_per_request = _pages_per_request((live_widths, starts) for starts in prefix_pairs)
    first_page = 1 + batch * pages_per_request
    pages = first_page + 2 * tokens
    qli_config = QLIMetadataConfig(32, 128, 1)
    buffers = QLIMetadataBuffers(qli_config, tokens)
    op = DeviceOperator.get_indexer_metadata_op()
    table = (1 + torch.randperm(first_page - 1, dtype=torch.int32)).view(batch, -1)
    visibility = _visibility(width, batch)
    rows = index_rows(live_widths, (False,) * batch, 0, device, tree_width=width)
    chunks = _page_chunks(pages)
    keys = torch.empty((pages, PAGE, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((pages, PAGE, 1, 1), dtype=torch.float32, device=device)
    for chunk in chunks:
        samples = torch.randn(keys[chunk].shape, device=device).mul_(4).to(keys.dtype)
        keys[chunk].view(torch.int32).copy_(samples.view(torch.int32))
        scales[chunk].uniform_(1, 2)
    query = torch.randn(tokens, 32, 128, device=device).mul_(4).to(torch.float8_e4m3fn)
    weights = torch.rand(tokens, 32, device=device)
    query_scale = torch.ones_like(weights)
    indexer = SimpleNamespace(
        enable_sparse_li_c8=True,
        enable_sparse_li_c4=False,
        n_head=32,
        head_dim=128,
        k_cache=SimpleNamespace(kv_cache=(keys, scales)),
        use_torch_npu_lightning_indexer=False,
        topk_tokens=2048,
    )
    # Keep the exact pre-replay bytes on the NPU for large external probes.
    ref_keys = keys[:first_page].view(torch.int32).clone()
    ref_scales = scales[:first_page].clone()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.default_stream())
    graph = torch.npu.NPUGraph()
    plan = None
    with torch.npu.stream(stream):
        for trial, prefixes in enumerate(prefix_pairs):
            seq = torch.tensor(prefixes, device=device, dtype=torch.int32) + width
            expected = make_index_plan(rows.cpu(), visibility, seq.cpu(), table, first_page)
            plan = fill_index_plan(rows, visibility.to(device), seq, table.to(device), first_page, plan)
            for field, reference in vars(expected).items():
                assert torch.equal(getattr(plan, field).cpu(), reference), field
            inputs = buffers.build("verify", torch.nn.functional.pad(plan.ends, (1, 0)), plan.lengths, op)
            if trial == 0:
                select = TreeTopKSelector(plan, first_page, inputs)
                for _ in range(2):
                    select(query, weights, indexer, None, query_scale)
                stream.synchronize()
                with torch.npu.graph(graph, stream=stream):
                    output = select(query, weights, indexer, None, query_scale)
                # The graph capture can consume metadata. Generate fresh values for replay.
                buffers.build("verify", torch.nn.functional.pad(plan.ends, (1, 0)), plan.lengths, op)
            graph.replay()
            actual = output.view(tokens, -1).cpu()
            staged = keys[first_page:].view(torch.int32).cpu().flatten(0, 1)
            staged_scales = scales[first_page:].cpu().flatten(0, 1)
            safe_sources = expected.sources.flatten().clamp_min(0).to(device=device, dtype=torch.int64)
            expected_keys = ref_keys.flatten(0, 1).index_select(0, safe_sources).view(tokens, PAGE + width, 1, 32)
            expected_scales = ref_scales.flatten(0, 1).index_select(0, safe_sources).view(tokens, PAGE + width, 1, 1)
            expected_keys, expected_scales = expected_keys.cpu(), expected_scales.cpu()
            for row, topk in enumerate(actual):
                request, node = divmod(row, width)
                prefix = prefixes[request]
                ancestry = _expected_path(width, batch, request, node)
                visible = [prefix + i for i in ancestry]
                slots = list(range(prefix // PAGE * PAGE, prefix)) + visible
                sources = [int(table[request, p // PAGE]) * PAGE + p % PAGE for p in slots]
                region = slice(2 * row * PAGE, 2 * row * PAGE + len(slots))
                assert expected.sources[row, : len(slots)].tolist() == sources
                assert torch.equal(staged[region], expected_keys[row, : len(slots)])
                assert torch.equal(staged_scales[region], expected_scales[row, : len(slots)])
                chosen = topk[topk >= 0].tolist()
                assert len(chosen) == len(set(chosen)) == min(prefix + len(visible), 2048)
                assert all(pos < prefix or pos in visible for pos in chosen)
    for chunk in _page_chunks(first_page):
        assert torch.equal(keys[chunk].view(torch.int32).cpu(), ref_keys[chunk].cpu())
        assert torch.equal(scales[chunk].cpu(), ref_scales[chunk].cpu())


@torch.inference_mode()
def test_dsa_tree_qsfa_matches_private_sequences_across_page():
    """Trailing -1 entries after the branch depth must not contribute to attention."""
    torch.npu.set_device(0)
    assert enable_custom_op()
    torch.manual_seed(123)
    prefix = PAGE - 1
    n = 2 * PAGE
    fp8 = torch.float8_e4m3fn
    key = (torch.randn(n, 1, 512) * 2).to(fp8)
    rope = torch.randn(n, 1, 64).bfloat16()
    scales = torch.rand(n, 1, 4) * 0.1 + 0.05
    raw = torch.cat([x.view(torch.uint8) for x in (key, rope, scales)], dim=-1)
    query = torch.randn(WIDTH, 8, 576).bfloat16().to("npu")
    indices = torch.full((WIDTH, 1, 2048), -1, dtype=torch.int32)
    private = torch.zeros(WIDTH, n, 1, 656, dtype=torch.uint8)
    dense = indices.clone()
    lengths = []
    paths = [[0]]
    for row in range(WIDTH):
        if row:
            paths.append(paths[(row - 1) // 2] + [row])
        slots = [*range(prefix), *(prefix + i for i in paths[row])]
        length = len(slots)
        lengths.append(length)
        private[row, :length] = raw[slots]
        indices[row, 0, :length] = torch.tensor(slots)
        dense[row, 0, :length] = torch.arange(length)
    impl = SimpleNamespace(
        qk_rope_head_dim=64, scale=256**-0.5, is_kimi_k31=False, use_glm_int8_qsfa=False, sfa_qsfa_tile_size=128
    )

    def run(cache, ids, q_ends, kv_lens, tree, share=False):
        table = torch.arange(2 * len(kv_lens), dtype=torch.int32, device="npu").view(-1, 2)
        if share:
            table = table[:1].repeat(len(kv_lens), 1)
        return DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            query[..., :512],
            query[..., 512:],
            (cache.view(-1, PAGE, 1, 656).view(fp8).to("npu"),),
            ids.to("npu"),
            SimpleNamespace(block_table=table, trim_tree_padding=tree),
            torch.tensor(q_ends, dtype=torch.int32, device="npu"),
            torch.tensor(kv_lens, dtype=torch.int32, device="npu"),
        ).cpu()

    expected = run(private, dense, list(range(1, WIDTH + 1)), lengths, False)
    actual = run(raw, indices, [WIDTH], [prefix + WIDTH], True)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Only query ends, visible counts and the view of the original page
    # table change. Keep sparse indices mapped to the packed records.
    view = run(raw, indices, list(range(1, WIDTH + 1)), lengths, False, share=True)
    torch.testing.assert_close(view, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_dsa_tree_stage_partial_paths_and_pads():
    """Check every byte, including guard slots, over refreshes of the same buffers."""
    torch.npu.set_device(0)
    torch.manual_seed(244)
    widths = (15, 1, 4, 39)
    rows = index_rows(widths, (False, False, False, True), 32, torch.device("cpu"))
    # Use the same 16K table pitch as serving, with two allocated pages per request.
    table = torch.zeros((len(widths), 128), dtype=torch.int32)
    table[:, :2] = torch.tensor([[3, 7], [5, 8], [6, 1], [4, 2]], dtype=torch.int32)
    first = 9
    size = first + 2 * len(rows) + 1
    data = torch.randint(-(2**31), 2**31 - 1, (size, PAGE, 1, 32), dtype=torch.int32)
    scales = torch.rand(size, PAGE, 1, 1) + 1
    keys = data.npu()
    factors = scales.npu()
    plan = None
    for tail in (127, 0, 120):
        visibility = torch.eye(15, dtype=torch.bool).repeat(len(widths), 1, 1)
        visibility[0] = torch.ones(15, 15, dtype=torch.bool).tril()
        lens = torch.tensor([tail + widths[0], 88, 128 + widths[2], widths[3]], dtype=torch.int32)
        ref = make_index_plan(rows, visibility, lens, table, first)
        plan = fill_index_plan(rows.npu(), visibility.npu(), lens.npu(), table.npu(), first, plan)
        expected = data.clone().flatten(0, 1)
        s = scales.clone().flatten(0, 1)
        for r, slot in enumerate(ref.sources):
            active = torch.where(slot >= 0)[0]
            dst = (first + 2 * r) * PAGE + active
            expected[dst] = data.flatten(0, 1)[slot[active].long()]
            s[dst] = scales.flatten(0, 1)[slot[active].long()]
        keys.copy_(data)
        factors.copy_(scales)
        stage_index_keys_((keys.view(torch.float8_e4m3fn), factors), plan, first)
        assert torch.equal(keys.cpu().flatten(0, 1), expected)
        assert torch.equal(factors.cpu().flatten(0, 1), s)


@pytest.mark.parametrize("width", TREE_WIDTHS)
def test_dsa_tree_qsfa_replay_path_counts(width):
    run_dsa_tree_qsfa_replay_path_counts(width)


def make_qsfa_cache(pages, device):
    """Fill independent MLA pages in small chunks to bound host memory."""
    packed = torch.empty((pages, PAGE, 1, 656), dtype=torch.uint8, device=device)
    for chunk in _page_chunks(pages):
        shape = (chunk.stop - chunk.start, PAGE, 1)
        key = torch.randn(*shape, 512).mul_(2).to(torch.float8_e4m3fn)
        rope = torch.randn(*shape, 64).bfloat16()
        scales = torch.rand(*shape, 4).mul_(0.1).add_(0.05)
        packed[chunk].copy_(torch.cat([x.view(torch.uint8) for x in (key, rope, scales)], dim=-1))
    return packed.view(torch.float8_e4m3fn)


@torch.inference_mode()
def run_dsa_tree_qsfa_replay_path_counts(width, cases=None, *, cache=None):
    """Replay one captured TND layout after changing page owners, depth and active row count."""
    torch.npu.set_device(0)
    assert enable_custom_op()
    torch.manual_seed(367)
    ordered_trials = ()
    if cases is None and width == WIDTH:
        cases = (
            ((16, 16), (127, 2047)),
            ((12, 15), (2048, 1)),
            ((1, 16), (127, 3967)),
            ((16, 16), (2044, 120)),
            ((16, 16), (1367, 1412)),
            ((16, 16), (1392, 1250)),
        )
        ordered_trials = (4, 5)
    elif cases is None:
        cases = (
            ((width, width), (127, 2047)),
            ((width - 3, width - 1), (4095, 8191)),
            ((1, width), (127, 16384 - width)),
        )
    batch = len(cases[0][0])
    tokens = batch * width
    assert tuple(cases[0][0]) == (width,) * batch, "Capture requires a full-width initial batch"
    # Distinct requests and physical pages, with 0 reserved as the null page.
    pages_per_request = _pages_per_request(cases)
    pages = 1 + batch * pages_per_request
    query = torch.randn(tokens, 8, 576).bfloat16().npu()
    if cache is None:
        cache = make_qsfa_cache(pages, query.device)
    assert cache.shape == (pages, PAGE, 1, 656) and cache.dtype == torch.float8_e4m3fn
    impl = SimpleNamespace(
        qk_rope_head_dim=64, scale=256**-0.5, is_kimi_k31=False, use_glm_int8_qsfa=False, sfa_qsfa_tile_size=128
    )

    def run(n, ids, table, ends, lengths, trim):
        return DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            query[:n, :, :512],
            query[:n, :, 512:],
            (cache,),
            ids[:n],
            SimpleNamespace(block_table=table, trim_tree_padding=trim),
            ends,
            lengths,
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.default_stream())
    graph = torch.npu.NPUGraph()
    plan = view = None
    visible = _visibility(width, batch)
    visible_npu = visible.npu()
    with torch.npu.stream(stream):
        static_ids = torch.empty(tokens, 1, 2048, dtype=torch.int32, device="npu")
        for trial, (widths, prefix) in enumerate(cases):
            rows = index_rows(widths, (False,) * batch, tokens, torch.device("cpu"), tree_width=width)
            orig = torch.randperm(pages - 1, dtype=torch.int32).view(batch, -1) + 1
            lens = torch.tensor([n + p for n, p in zip(widths, prefix, strict=True)], dtype=torch.int32)
            host = make_index_plan(rows, visible, lens, orig, pages)
            num_live = sum(widths)
            ids = torch.full((tokens, 1, 2048), -1, dtype=torch.int32)
            for i, (owner, node, _, _) in enumerate(rows[:num_live].tolist()):
                start = prefix[owner]
                path = _expected_path(width, batch, owner, node)
                assert start + len(path) == host.lengths[i]
                # Include all ancestors and spread the selected history over the prefix.
                # The intermediate multiply uses int64 even though the IDs fit in int32.
                count = min(start, 2048 - len(path))
                history = torch.arange(count, dtype=torch.int64) * max(0, start - 1) // max(1, count - 1)
                live = torch.cat((history.int(), torch.tensor([start + j for j in path], dtype=torch.int32)))
                if trial not in ordered_trials:
                    subset = live[torch.randperm(len(live))]
                else:
                    # Reuse the graph with a contiguous prefix, then with
                    # only two interior slots out of order. Both endpoints
                    # of the first 32-slot group still look sequential.
                    subset = live.clone()
                    if trial == 5:
                        subset[[5, 17]] = subset[[17, 5]]
                ids[i, 0, : len(subset)] = subset
            static_ids.copy_(ids)
            table = orig.npu()
            rows_npu, lens_npu = rows.npu(), lens.npu()
            plan = fill_index_plan(rows_npu, visible_npu, lens_npu, table, pages, plan)
            view = TreeSFARows.build(rows_npu, plan, table, None if view is None else view.block_table)
            ends = torch.tensor(widths, dtype=torch.int32).cumsum(0, dtype=torch.int32).npu()
            expected = run(num_live, static_ids, table, ends, lens_npu, True)
            if trial == 0:
                for _ in range(2):
                    run(tokens, static_ids, view.block_table, view.ends, view.lengths, False)
                    run(tokens, static_ids, view.block_table, view.ends, view.lengths, True)
                stream.synchronize()
                with torch.npu.graph(graph, stream=stream):
                    output = run(tokens, static_ids, view.block_table, view.ends, view.lengths, False)
                    ordered = run(tokens, static_ids, view.block_table, view.ends, view.lengths, True)
            graph.replay()
            assert torch.isfinite(expected).all()
            bits = expected.cpu().view(torch.int16)
            assert torch.equal(output[:num_live].cpu().view(torch.int16), bits)
            assert torch.equal(ordered[:num_live].cpu().view(torch.int16), bits)


@pytest.mark.parametrize("tree_width", TREE_WIDTHS)
@torch.inference_mode()
def test_dsa_tree_short_slots_match_qli_before_threshold(tree_width):
    """Check the order (not just the set) on the actual A5 C8 indexer."""
    torch.npu.set_device(0)
    torch.manual_seed(2026)
    device = torch.device("npu")
    first = 8 * 128 + 1
    pages = first + 2 * tree_width * 8
    buffers = QLIMetadataBuffers(QLIMetadataConfig(32, 128, 1), tree_width * 8)
    table = (1 + torch.randperm(first - 1, dtype=torch.int32)).view(8, -1).to(device)
    keys = (torch.randn(pages, PAGE, 1, 128) * 3).to(torch.float8_e4m3fn).to(device)
    scales = (torch.rand(pages, PAGE, 1, 1) + 1).to(device)
    indexer = SimpleNamespace(
        enable_sparse_li_c8=True,
        enable_sparse_li_c4=False,
        n_head=32,
        head_dim=128,
        k_cache=SimpleNamespace(kv_cache=(keys, scales)),
        use_torch_npu_lightning_indexer=False,
        topk_tokens=2048,
    )
    op = DeviceOperator.get_indexer_metadata_op()
    cases = [
        ((16,), (False,), (2031,)),
        ((16, 16), (False, False), (127, 2031)),
        ((16,) * 4, (False,) * 4, (0, 128, 1361, 2030)),
        ((16,) * 8, (False,) * 8, (0, 1, 33, 116, 512, 1021, 1431, 2031)),
        ((12, 1, 15), (False, False, False), (123, 2046, 120)),
        ((16, 1350, 16, 16), (False, True, False, False), (1492, 0, 1623, 1900)),
        ((16,) * 7 + (1353,), (False,) * 7 + (True,), (1520, 127, 204, 980, 1582, 1347, 2031, 0)),
        ((413, 16, 177, 3), (True, False, True, False), (1632, 1378, 42, 130)),
    ]
    if tree_width != WIDTH:
        # Exercise the last eligible length and a full 512-row lookup for W64.
        cases = [((tree_width,) * 8, (False,) * 8, (0, 1, 33, 116, 512, 1021, 1431, 2047 - tree_width))]
    for widths, prefills, starts in cases:
        n, tokens = len(widths), sum(widths)
        rows = index_rows(widths, prefills, 0, device, tree_width=tree_width)
        lengths = torch.tensor([s + w for s, w in zip(starts, widths, strict=True)], dtype=torch.int32, device=device)
        query = (torch.randn(tokens, 32, 128) * 2).to(torch.float8_e4m3fn).to(device)
        scale = torch.ones(tokens, 32, device=device)
        weights = torch.rand_like(scale)
        output = rows.new_full((tokens + 3, 1, 2048), 123)
        path = torch.eye(tree_width - 1, dtype=torch.bool).repeat(n, 1, 1)
        path[:, -1, 1] = True
        plan = None
        for vis in (path, torch.ones_like(path).tril()):
            plan = fill_index_plan(rows, vis.to(device), lengths, table[:n], first, plan)
            args = buffers.build(
                ("qli", plan.ends.numel()), torch.nn.functional.pad(plan.ends, (1, 0)), plan.lengths, op
            )
            expected = TreeTopKSelector(plan, first, args)(query, weights, indexer, None, scale)
            slots = short_tree_topk_(output, plan)
            assert torch.equal(slots[:tokens].cpu(), expected.view(tokens, 1, 2048).cpu()), (widths, starts)
            assert (slots[tokens:].cpu() == -1).all()


@torch.inference_mode()
def test_non_tree_fp8_lse_on_matching_w16_geometry():
    """Ordinary causal rows can match every W16 dimension and still require LSE."""
    torch.npu.set_device(0)
    assert enable_custom_op()
    prefix = 2048 - WIDTH // 2
    pages = (prefix + WIDTH + PAGE - 1) // PAGE
    rng = torch.Generator().manual_seed(173)
    table = torch.randperm(pages, generator=rng, dtype=torch.int32)
    # Zero queries make the attention uniform. Each physical page has its
    # own constant value so an incorrect page-table lookup changes the mean.
    values = 1 + torch.arange(pages) % 4
    key = values[:, None, None, None].expand(pages, PAGE, 1, 512).to(torch.float8_e4m3fn).contiguous()
    rope = torch.zeros(pages, PAGE, 1, 64, dtype=torch.bfloat16)
    scales = torch.ones(pages, PAGE, 1, 4, dtype=torch.float32)
    raw = torch.cat([part.view(torch.uint8) for part in (key, rope, scales)], dim=-1)
    ids = torch.full((WIDTH, 1, 2048), -1, dtype=torch.int32)
    expected = torch.empty(WIDTH)
    counts = torch.empty(WIDTH)
    for i in range(WIDTH):
        valid = torch.randperm(prefix + i + 1, generator=rng)[:2048]
        ids[i, 0, : len(valid)] = valid
        expected[i] = values[table[valid // PAGE].long()].float().mean()
        counts[i] = len(valid)
    query = torch.zeros((WIDTH, 8, 576), dtype=torch.bfloat16, device="npu")
    args = (
        SimpleNamespace(qk_rope_head_dim=64, scale=256**-0.5, is_kimi_k31=False, use_glm_int8_qsfa=False),
        query[..., :512],
        query[..., 512:],
        (raw.view(torch.float8_e4m3fn).npu(),),
        ids.npu(),
        SimpleNamespace(block_table=table[None].npu()),
        torch.tensor([WIDTH], dtype=torch.int32, device="npu"),
        torch.tensor([prefix + WIDTH], dtype=torch.int32, device="npu"),
    )
    # Without tree metadata the usual GLM case uses the SDK. Asking for
    # softmax statistics selects the ordinary causal custom kernel.
    native = DeviceOperator.execute_sparse_flash_attention_process(*args)
    out, maximum, denominator = DeviceOperator.execute_sparse_flash_attention_process(*args, return_lse=True)
    for result in (native, out):
        torch.testing.assert_close(
            result.cpu().float(), expected[:, None, None].expand(WIDTH, 8, 512), atol=0.016, rtol=0
        )
    assert torch.equal(maximum.cpu(), torch.zeros(1, WIDTH, 8))
    assert torch.equal(denominator.cpu(), counts[None, :, None].expand(1, WIDTH, 8))
