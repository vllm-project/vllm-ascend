# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W16 device checks with the Ascend 950 FP8 indexer. No model download."""

from types import SimpleNamespace

import torch

from vllm_ascend.attention.indexer import QLIMetadataBuffers, QLIMetadataConfig
from vllm_ascend.attention.tree_attention.dsa_layout import PAGE, WIDTH, TreeSFARows, index_rows, make_index_plan
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.spec_decode.tree.dsa_tree import fill_index_plan, short_tree_topk_, stage_index_keys_
from vllm_ascend.ops.triton.spec_decode.tree.target_sample import merge_vocab_winners, tree_target_sample
from vllm_ascend.utils import enable_custom_op
from vllm_ascend.worker.v2.model_states.tree_dsa import TreeTopKSelector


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


@torch.inference_mode()
def test_dsa_tree_path_isolation():
    torch.npu.set_device(0)
    torch.manual_seed(19)
    device = torch.device("npu")
    qli_config = QLIMetadataConfig(32, 128, 1)
    buffers = QLIMetadataBuffers(qli_config, 2 * WIDTH)
    op = DeviceOperator.get_indexer_metadata_op()
    first_page = 81
    pages = first_page + 4 * WIDTH
    # Deliberately discontiguous pages. Branches are siblings except for
    # the last node which descends from node 2, skipping nodes 1 and 3..14.
    table = (1 + torch.randperm(first_page - 1, dtype=torch.int32)).view(2, -1)
    visibility = torch.eye(WIDTH - 1, dtype=torch.bool).repeat(2, 1, 1)
    visibility[:, -1, 1] = True
    rows = index_rows((WIDTH, WIDTH), (False, False), 0, device)
    keys = torch.randn(pages, PAGE, 1, 128, device=device).mul_(4).to(torch.float8_e4m3fn)
    scales = torch.rand(pages, PAGE, 1, 1, device=device).add_(1)
    query = torch.randn(2 * WIDTH, 32, 128, device=device).mul_(4).to(torch.float8_e4m3fn)
    weights = torch.rand(2 * WIDTH, 32, device=device)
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
    ref_keys = keys[:first_page].view(torch.int32).cpu().flatten(0, 1)
    ref_scales = scales[:first_page].cpu().flatten(0, 1)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.default_stream())
    graph = torch.npu.NPUGraph()
    plan = None
    with torch.npu.stream(stream):
        for trial, prefixes in enumerate(((127, 2047), (2048, 3070), (4095, 121))):
            seq = torch.tensor(prefixes, device=device, dtype=torch.int32) + WIDTH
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
            actual = output.view(2 * WIDTH, -1).cpu()
            staged = keys[first_page:].view(torch.int32).cpu().flatten(0, 1)
            staged_scales = scales[first_page:].cpu().flatten(0, 1)
            for row, topk in enumerate(actual):
                request, node = divmod(row, WIDTH)
                prefix = prefixes[request]
                ancestry = [0, 2, node] if node == WIDTH - 1 else ([0, node] if node else [0])
                visible = [prefix + i for i in ancestry]
                slots = list(range(prefix // PAGE * PAGE, prefix)) + visible
                sources = [int(table[request, p // PAGE]) * PAGE + p % PAGE for p in slots]
                region = slice(2 * row * PAGE, 2 * row * PAGE + len(slots))
                assert torch.equal(staged[region], ref_keys[sources])
                assert torch.equal(staged_scales[region], ref_scales[sources])
                chosen = topk[topk >= 0].tolist()
                assert len(chosen) == len(set(chosen)) == min(prefix + len(visible), 2048)
                assert all(pos < prefix or pos in visible for pos in chosen)
    assert torch.equal(keys[:first_page].view(torch.int32).cpu().flatten(0, 1), ref_keys)
    assert torch.equal(scales[:first_page].cpu().flatten(0, 1), ref_scales)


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


@torch.inference_mode()
def test_dsa_tree_qsfa_replay_path_counts():
    """Replay one captured TND layout after changing page owners, depth and active row count."""
    torch.npu.set_device(0)
    torch.manual_seed(367)
    fp8 = torch.float8_e4m3fn
    # Distinct requests and physical pages, with 0 reserved as the null page.
    pages = 65
    query = torch.randn(2 * WIDTH, 8, 576).bfloat16().npu()
    key = (torch.randn(pages, PAGE, 1, 512) * 2).to(fp8)
    rope = torch.randn(pages, PAGE, 1, 64).bfloat16()
    scales = torch.rand(pages, PAGE, 1, 4) * 0.1 + 0.05
    cache = torch.cat([x.view(torch.uint8) for x in (key, rope, scales)], dim=-1).view(fp8).npu()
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
    with torch.npu.stream(stream):
        static_ids = torch.empty(2 * WIDTH, 1, 2048, dtype=torch.int32, device="npu")
        cases = (
            ((16, 16), (127, 2047)),
            ((12, 15), (2048, 1)),
            ((1, 16), (127, 3967)),
            ((16, 16), (2044, 120)),
            ((16, 16), (1367, 1412)),
            ((16, 16), (1392, 1250)),
        )
        for trial, (widths, prefix) in enumerate(cases):
            rows = index_rows(widths, (False, False), 2 * WIDTH, torch.device("cpu"))
            orig = torch.randperm(pages - 1, dtype=torch.int32).view(2, -1) + 1
            visible = torch.eye(15, dtype=torch.bool).repeat(2, 1, 1)
            visible[1] = torch.ones(15, 15, dtype=torch.bool).tril()
            lens = torch.tensor([n + p for n, p in zip(widths, prefix, strict=True)], dtype=torch.int32)
            host = make_index_plan(rows, visible, lens, orig, pages)
            ids = torch.full((2 * WIDTH, 1, 2048), -1, dtype=torch.int32)
            for i, (owner, node, _, _) in enumerate(rows[: sum(widths)].tolist()):
                start = prefix[owner]
                path = [0] if node <= 0 else ([0, node] if not owner else list(range(node + 1)))
                live = torch.tensor([*range(start), *(start + j for j in path)], dtype=torch.int32)
                assert len(live) == host.lengths[i]
                if trial < 4:
                    subset = live[torch.randperm(len(live))[:2048]]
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
            plan = fill_index_plan(rows.npu(), visible.npu(), lens.npu(), table, pages, plan)
            view = TreeSFARows.build(rows.npu(), plan, table, None if view is None else view.block_table)
            ends = torch.tensor([widths[0], sum(widths)], dtype=torch.int32, device="npu")
            expected = run(sum(widths), static_ids, table, ends, lens.npu(), True)
            if trial == 0:
                for _ in range(2):
                    run(2 * WIDTH, static_ids, view.block_table, view.ends, view.lengths, False)
                    run(2 * WIDTH, static_ids, view.block_table, view.ends, view.lengths, True)
                stream.synchronize()
                with torch.npu.graph(graph, stream=stream):
                    output = run(2 * WIDTH, static_ids, view.block_table, view.ends, view.lengths, False)
                    ordered = run(2 * WIDTH, static_ids, view.block_table, view.ends, view.lengths, True)
            graph.replay()
            assert torch.isfinite(expected).all()
            bits = expected.cpu().view(torch.int16)
            assert torch.equal(output[: sum(widths)].cpu().view(torch.int16), bits)
            assert torch.equal(ordered[: sum(widths)].cpu().view(torch.int16), bits)


@torch.inference_mode()
def test_dsa_tree_short_slots_match_qli_before_threshold():
    """Check the order (not just the set) on the actual A5 C8 indexer."""
    torch.npu.set_device(0)
    torch.manual_seed(2026)
    device = torch.device("npu")
    first = 8 * 128 + 1
    pages = first + 2 * WIDTH * 8
    buffers = QLIMetadataBuffers(QLIMetadataConfig(32, 128, 1), 128)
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
    for widths, prefills, starts in [
        ((16,), (False,), (2031,)),
        ((16, 16), (False, False), (127, 2031)),
        ((16,) * 4, (False,) * 4, (0, 128, 1361, 2030)),
        ((16,) * 8, (False,) * 8, (0, 1, 33, 116, 512, 1021, 1431, 2031)),
        ((12, 1, 15), (False, False, False), (123, 2046, 120)),
        ((16, 1350, 16, 16), (False, True, False, False), (1492, 0, 1623, 1900)),
        ((16,) * 7 + (1353,), (False,) * 7 + (True,), (1520, 127, 204, 980, 1582, 1347, 2031, 0)),
        ((413, 16, 177, 3), (True, False, True, False), (1632, 1378, 42, 130)),
    ]:
        n, tokens = len(widths), sum(widths)
        rows = index_rows(widths, prefills, 0, device)
        lengths = torch.tensor([s + w for s, w in zip(starts, widths, strict=True)], dtype=torch.int32, device=device)
        query = (torch.randn(tokens, 32, 128) * 2).to(torch.float8_e4m3fn).to(device)
        scale = torch.ones(tokens, 32, device=device)
        weights = torch.rand_like(scale)
        output = rows.new_full((tokens + 3, 1, 2048), 123)
        path = torch.eye(WIDTH - 1, dtype=torch.bool).repeat(n, 1, 1)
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
