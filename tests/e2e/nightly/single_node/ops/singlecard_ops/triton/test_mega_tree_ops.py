# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from heapq import heappop, heappush
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
from vllm_ascend.ops.triton.spec_decode.tree import tree_conv
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import fill_tree_attention_mask_triton
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores
from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import (
    GDNTreePageBatch,
    GDNTreePagePointers,
    build_gdn_tree_state_and_conv_indices,
)
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance, TreeLayout
from vllm_ascend.worker.v2.tree_spec_manager import TreeCommitCoordinator


@pytest.mark.parametrize(("width", "causal"), [(3, False), (5, False), (67, True)])
def test_mask_with_prefix_and_truncated_siblings(width, causal):
    visibility = torch.eye(4, dtype=torch.bool)
    visibility[2:, 0] = True
    # Cross both a Q tile and a KV tile, with a different prefix per request.
    roots = torch.tensor([2, 127], dtype=torch.int32)
    mask = torch.empty((2, 1, width, 256), dtype=torch.int8, device="npu")
    fill_tree_attention_mask_triton(mask, visibility.expand(2, -1, -1).npu(), roots.npu(), causal=causal)
    expected = torch.ones_like(mask, device="cpu")
    for row, root in enumerate(roots.tolist()):
        if causal:
            expected[row, 0] = torch.arange(256) > root + torch.arange(width)[:, None]
        else:
            expected[row, 0, :, : root + 1] = 0
            expected[row, 0, 1:, root + 1 : root + width] = ~visibility[: width - 1, : width - 1]
    torch.testing.assert_close(mask.cpu(), expected)


@pytest.fixture(scope="module")
def sorted_candidates():
    depth, candidates = 15, 64
    ids = torch.arange(depth * candidates, dtype=torch.int32).view(1, depth, candidates)
    ranks = torch.arange(candidates).view(1, 1, 1, candidates)
    parent_slots = torch.arange(candidates).view(1, 1, candidates, 1)
    levels = torch.arange(depth).view(1, depth, 1, 1)
    # Sorted negative edge scores keep cumulative scores exact in FP32.
    scores = (-1024 * (ranks + 1) - 8 * parent_slots - levels).float()
    slots = (candidates - 1 - ranks).expand_as(scores).int().contiguous()
    return ids.tolist()[0], scores.tolist()[0], slots.tolist()[0], ids.npu(), scores.npu(), slots.npu()


def _reference_tree(ids, scores, slots, budget, child_count):
    pending = []

    def expand(parent, depth, slot, score):
        if depth < len(ids):
            for rank in range(child_count):
                child_score = score + scores[depth][slot][rank]
                heappush(pending, (-child_score, parent, rank, depth, slots[depth][slot][rank]))

    expand(0, 0, 0, 0.0)
    tokens, depths, parents = [], [], []
    children = [[] for _ in range(budget + 1)]
    for node in range(1, budget + 1):
        neg_score, parent, _, depth, slot = heappop(pending)
        tokens.append(ids[depth][slot])
        depths.append(depth + 1)
        parents.append(parent)
        children[parent].append(node)
        expand(node, depth + 1, slot, -neg_score)

    visibility = torch.eye(budget, dtype=torch.bool)
    for row, parent in enumerate(parents):
        while parent:
            visibility[row, parent - 1] = True
            parent = parents[parent - 1]
    first = [siblings[-1] if siblings else -1 for siblings in children]
    sibling = [-1] * (budget + 1)
    for siblings in children:
        for previous, current in zip(siblings, siblings[1:]):
            sibling[current] = previous
    return tokens, depths, parents, visibility, first, sibling


@pytest.mark.parametrize("budget", range(1, 129))
def test_best_first_tree_matches_heap_reference(budget, sorted_candidates):
    ids, scores, slots, device_ids, device_scores, device_slots = sorted_candidates
    child_count = 32 if budget <= 32 else 64
    layout = TreeLayout(
        tokens=torch.empty((1, budget), dtype=torch.int32, device="npu"),
        depths=torch.empty((1, budget), dtype=torch.int32, device="npu"),
        parents=torch.empty((1, budget), dtype=torch.int32, device="npu"),
        num_nodes=torch.empty(1, dtype=torch.int32, device="npu"),
        visibility=torch.empty((1, budget, budget), dtype=torch.bool, device="npu"),
        first_child=torch.empty((1, budget + 1), dtype=torch.int32, device="npu"),
        next_sibling=torch.empty((1, budget + 1), dtype=torch.int32, device="npu"),
    )
    result = build_tree_from_sorted_child_scores(
        device_ids,
        device_scores[..., :child_count].contiguous(),
        device_slots[..., :child_count].contiguous(),
        layout,
    )

    expected = _reference_tree(ids, scores, slots, budget, child_count)
    for actual, reference in zip(
        (result.tokens, result.depths, result.parents, result.visibility, result.first_child, result.next_sibling),
        expected,
    ):
        reference = torch.as_tensor(reference, dtype=actual.dtype)
        torch.testing.assert_close(actual[0].cpu(), reference, rtol=0, atol=0)
    assert result.num_nodes.cpu().tolist() == [budget]


@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("dim_first", [False, True], ids=["column-first", "dim-first"])
def test_tree_conv_matches_causal_window(width, dim_first, monkeypatch):
    monkeypatch.setattr(tree_conv, "is_conv_state_dim_first", lambda: dim_first)
    device = "npu"
    conv_dim = 128
    history = torch.tensor([2.0, 3.0, 5.0, 7.0], dtype=torch.float32)[-(width - 1) :]
    activations = torch.tensor([11.0, 13.0], dtype=history.dtype)
    # Distinct last two weights catch tap 4 reusing tap 3 when width is 5.
    tap_weights = torch.tensor([1.0, -1.0, 4.0, 2.0, 3.0], dtype=history.dtype)[-width:]
    x = activations.to(device).unsqueeze(1).repeat(1, conv_dim)
    weight = tap_weights.to(device).repeat(conv_dim, 1)

    # Two nodes on one branch. The second node's window includes the first node.
    nodes = activations.numel()
    conv_state = torch.zeros((1, width - 1 + nodes, conv_dim), dtype=x.dtype, device=device)
    conv_state[0, : width - 1, :] = history.to(device).unsqueeze(1)
    if dim_first:
        conv_state = conv_state.transpose(1, 2).contiguous()

    node_offsets = torch.arange(nodes, dtype=torch.int32, device=device).unsqueeze(1)
    window_rows = node_offsets + torch.arange(width, dtype=torch.int32, device=device)
    out = tree_conv.tree_causal_conv1d_triton(
        x,
        weight,
        conv_state,
        cache_indices=torch.zeros((1, nodes), dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, nodes], dtype=torch.int32, device=device),
        window_rows=window_rows,
        prefix_src=torch.arange(width - 1, dtype=torch.int32, device=device).unsqueeze(0),
        bias=None,
        activation=False,
    )

    signal = torch.cat((history, activations))
    expected = (signal.unfold(0, width, 1) * tap_weights).sum(dim=1)
    torch.testing.assert_close(out.cpu(), expected.unsqueeze(1).expand_as(x), rtol=0, atol=0)

    state_columns = conv_state.transpose(1, 2) if dim_first else conv_state
    torch.testing.assert_close(state_columns[0, width - 1 :, :], x, rtol=0, atol=0)


@pytest.mark.parametrize("budget", [1, 3, 16, 32, 128])
def test_tree_conv_follows_each_nodes_ancestors(budget):
    width, conv_dim = 5, 128
    slots = budget + 1
    # Nodes 1 and 2 are siblings. Node 3 descends from node 1, skipping node 2.
    paths = [[0], [0, 1], [0, 2], [0, 1, 3]]
    paths.extend([0, 2, node] for node in range(4, slots))
    paths = paths[:slots]
    parents = torch.tensor([[path[-2] for path in paths[1:]]], device="npu")
    depths = torch.tensor([[len(path) - 1 for path in paths[1:]]], device="npu")
    counts = torch.tensor([budget], dtype=torch.int32, device="npu")
    _, window_rows, prefix_src = build_gdn_tree_state_and_conv_indices(
        parents,
        counts,
        depths,
        torch.ones_like(counts),
        torch.zeros((1, 16), dtype=torch.int32, device="npu"),
        torch.zeros_like(counts),
        width,
    )

    history = torch.tensor([2.0, 3.0, 5.0, 7.0])
    activations = torch.arange(11, 11 + slots, dtype=torch.float32)
    tap_weights = torch.tensor([1.0, -1.0, 4.0, 2.0, 3.0])
    x = activations[:, None].repeat(1, conv_dim).npu()
    weight = tap_weights.repeat(conv_dim, 1).npu()
    state_columns = torch.zeros((1, width - 1 + slots, conv_dim), device="npu")
    state_columns[0, : width - 1] = history.npu()[:, None]
    conv_state = state_columns.transpose(1, 2) if tree_conv.is_conv_state_dim_first() else state_columns
    out = tree_conv.tree_causal_conv1d_triton(
        x,
        weight,
        conv_state,
        cache_indices=torch.zeros((1, slots), dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, slots], dtype=torch.int32, device="npu"),
        window_rows=window_rows,
        prefix_src=prefix_src,
        bias=None,
        activation=False,
    )

    # Build the reference windows directly from the specified root-to-node paths.
    windows = torch.stack([torch.cat((history, activations[path]))[-width:] for path in paths])
    expected = (windows * tap_weights).sum(dim=1)
    torch.testing.assert_close(out.cpu(), expected[:, None].expand_as(x), rtol=0, atol=0)
    torch.testing.assert_close(state_columns[0, width - 1 :], x, rtol=0, atol=0)


@pytest.mark.parametrize("slots", [2, 17, 33, 129])
def test_refresh_gdn_tree_pages_matches_copy_and_gather(slots):
    # Siblings share an initial column. The accepted root can start elsewhere.
    columns = torch.arange(slots, dtype=torch.int64, device="npu").unsqueeze(0) // 2
    columns[0, 0] = slots - 1
    batch = GDNTreePageBatch(GDNTreePagePointers())
    builder = Mock()
    groups = []
    for offset in (100, 1000):
        # The block table can contain columns beyond this verification row.
        src = torch.arange(offset, offset + slots + 2, dtype=torch.int32, device="npu").unsqueeze(0)
        dst = src.new_full((1, slots), -1)
        init = torch.full_like(dst, -1)
        metadata = SimpleNamespace(
            spec_state_indices_tensor=dst,
            spec_decode_metadata=SimpleNamespace(init_state_indices=init),
        )
        assert batch.add(columns, src, builder, metadata)
        groups.append((src, dst, init))

    batch.finish(columns)

    assert builder._finalize_metadata.call_count == len(groups)
    for src, dst, init in groups:
        pages = src[:, :slots]
        torch.testing.assert_close(dst, pages, rtol=0, atol=0)
        torch.testing.assert_close(init, pages.gather(1, columns), rtol=0, atol=0)


def _reference_recurrence(query, key, value, gate, beta, initial, parents, scale):
    states, outputs = [], []
    for node, parent in enumerate(parents):
        state = initial if parent is None else states[parent]
        state = state * gate[node].exp()[:, None, None]
        # This fixture has one query/key head shared by all value heads.
        q, k = query[node, 0].float(), key[node, 0].float()
        delta = (value[node].float() - state @ k) * beta[node, :, None].float()
        state = state + delta.unsqueeze(-1) * k
        states.append(state)
        outputs.append(state @ (q * scale))
    return torch.stack(outputs).to(torch.bfloat16), torch.stack(states)


@pytest.mark.parametrize("budget", [1, 3, 16, 32, 128])
def test_gdn_verification_reads_each_nodes_parent_page(budget):
    slots, value_heads, head_dim = budget + 1, 2, 128
    parents = [None, 0, 0, 1] + [2] * max(0, budget - 3)
    parents = parents[:slots]
    depths = ([1, 1] + [2] * budget)[:budget]
    counts = torch.tensor([budget], dtype=torch.int32, device="npu")
    init_columns, _, _ = build_gdn_tree_state_and_conv_indices(
        torch.tensor([parents[1:]], device="npu"),
        counts,
        torch.tensor([depths], device="npu"),
        torch.ones_like(counts),
        torch.zeros((1, 16), dtype=torch.int32, device="npu"),
        torch.zeros_like(counts),
        width=4,
    )

    query = torch.zeros((slots, 1, head_dim), dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    query[:, :, :2] = 1
    key[:, :, 0] = 1
    values = torch.arange(slots * value_heads * head_dim).reshape(slots, value_heads, head_dim)
    value = ((values // (2 * head_dim) + values % 11) % 17 - 8).to(torch.bfloat16)
    beta = torch.full((slots, value_heads), 0.5, dtype=torch.bfloat16)
    gate = torch.zeros((slots, value_heads), dtype=torch.float32)
    scale = 0.5
    initial = torch.full((value_heads, head_dim, head_dim), 0.25)
    expected_out, expected_states = _reference_recurrence(query, key, value, gate, beta, initial, parents, scale)

    # Use disjoint, reversed write pages. Root reads the historical value in
    # its own page, an ordinary child reads the page written by its parent.
    pages = torch.arange(slots, 0, -1, dtype=torch.int32, device="npu")
    state = torch.full((slots + 1, value_heads, head_dim, head_dim), -1.0, device="npu")
    state[slots].copy_(initial)
    out = npu_recurrent_gated_delta_rule_tree_triton(
        query.npu(),
        key.npu(),
        value.npu(),
        state,
        beta=beta.npu(),
        g=gate.npu(),
        scale=scale,
        actual_seq_lengths=torch.tensor([0, slots], dtype=torch.int32, device="npu"),
        ssm_state_indices=pages,
        init_state_indices=pages.gather(0, init_columns.flatten()),
    )

    # One-hot keys and dyadic operands make these fixture results exact.
    torch.testing.assert_close(out.cpu(), expected_out, rtol=0, atol=0)
    actual_states = state.cpu()
    torch.testing.assert_close(actual_states[1:].flip(0), expected_states, rtol=0, atol=0)
    torch.testing.assert_close(actual_states[0], torch.full_like(initial, -1), rtol=0, atol=0)


@pytest.mark.parametrize(("budget", "kernel_block_size"), [(3, 8), (16, 8), (32, 4), (128, 8)])
def test_accepted_path_moves_match_snapshot_reference(budget, kernel_block_size):
    device = "npu"
    slots, prefix, block_size, draft_depth = budget + 1, 7, 8, 15
    # Logical positions 8 and 9 are destinations. Node 2 is initially at
    # position 9, so the copy must preserve the original source payloads.
    accepted_nodes = [2, budget]
    path = accepted_nodes + [-1] * (draft_depth - len(accepted_nodes))
    page_count = (prefix + slots + block_size - 1) // block_size
    block_ids = list(range(page_count, 0, -1))
    head_dim = 128
    rows = torch.arange((page_count + 1) * block_size, dtype=torch.float32)
    key_snapshot = rows[:, None].expand(-1, head_dim).reshape(-1, kernel_block_size, 1, head_dim)
    value_snapshot = -key_snapshot
    keys, values = key_snapshot.contiguous().npu(), value_snapshot.contiguous().npu()
    query_snapshot = torch.arange(slots, dtype=torch.float32)[:, None].repeat(1, head_dim)
    query_rows = query_snapshot.npu()
    positions_snapshot = 100 + 3 * torch.arange(slots, dtype=torch.int64)
    positions = positions_snapshot.npu()
    block_table = torch.tensor([block_ids], dtype=torch.int32, device=device)
    prev_path = torch.full((1, 16), -99, dtype=torch.int32, device=device)
    prev_sampled = torch.zeros(1, dtype=torch.int32, device=device)
    model_state = SimpleNamespace(
        num_accepted_tokens_gpu=torch.zeros_like(prev_sampled),
        _tree_buffers=lambda _: (prev_path, prev_sampled),
    )
    runner = SimpleNamespace(
        num_speculative_steps=draft_depth,
        max_model_len=page_count * block_size,
        kernel_block_sizes=[kernel_block_size],
        compilation_config=SimpleNamespace(
            static_forward_context={"attention": SimpleNamespace(kv_cache=(keys, values))},
        ),
        req_states=SimpleNamespace(
            num_computed_tokens=SimpleNamespace(gpu=torch.tensor([prefix], dtype=torch.int32, device=device)),
        ),
        speculator=SimpleNamespace(draft_attn_layer_names=()),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["attention"], kv_cache_spec=SimpleNamespace())],
        ),
        block_tables=SimpleNamespace(block_tables=[SimpleNamespace(gpu=block_table)], block_sizes=[block_size]),
        cudagraph_manager=SimpleNamespace(hidden_states=query_rows, aux_hidden_states=[]),
    )
    batch = SimpleNamespace(
        tree_target_graph_desc=SimpleNamespace(cg_mode=CUDAGraphMode.FULL),
        query_start_loc=torch.tensor([0, slots], dtype=torch.int32, device=device),
        num_tokens=slots,
        positions=positions,
    )
    sampled = len(accepted_nodes) + 1
    committer = TreeCommitCoordinator(runner, model_state)
    committer.commit(
        torch.zeros(1, dtype=torch.int32, device=device),
        TreeAcceptance(
            path_node_ids=torch.tensor([path], dtype=torch.int64, device=device),
            num_sampled=torch.tensor([sampled], dtype=torch.int32, device=device),
            last_accepted_node_id=torch.tensor([accepted_nodes[-1]], dtype=torch.int64, device=device),
            active=torch.ones(1, dtype=torch.bool, device=device),
        ),
        num_rejected=torch.tensor([slots - sampled], dtype=torch.int32, device=device),
        input_batch=batch,
    )

    def physical_slot(position):
        page, offset = divmod(position, block_size)
        return divmod(block_ids[page] * block_size + offset, kernel_block_size)

    expected_keys, expected_values = key_snapshot.clone(), value_snapshot.clone()
    expected_queries, expected_positions = query_snapshot.clone(), positions_snapshot.clone()
    for destination, node in enumerate(accepted_nodes, start=1):
        src = physical_slot(prefix + node)
        dst = physical_slot(prefix + destination)
        expected_keys[dst] = key_snapshot[src]
        expected_values[dst] = value_snapshot[src]
        expected_queries[destination] = query_snapshot[node]
        expected_positions[destination] = positions_snapshot[0] + destination

    for actual, expected in (
        (keys, expected_keys),
        (values, expected_values),
        (query_rows, expected_queries),
        (positions, expected_positions),
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert model_state.num_accepted_tokens_gpu.cpu().tolist() == [accepted_nodes[-1] + 1]
    assert prev_sampled.cpu().tolist() == [sampled]
    assert prev_path.cpu().tolist() == [path + [-99]]
