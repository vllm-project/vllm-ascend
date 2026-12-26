# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card Triton tests for DSV4.1 A5 packed-cache commit, rings and query transport."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import empty_layout
from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import allocate_a5_scratch_plane
from vllm_ascend.ops.triton.spec_decode.tree.node_pool import build_ancestors
from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance
from vllm_ascend.worker.v2.spec_decode.tree.commit import commit_verified, publish_packed
from vllm_ascend.worker.v2.spec_decode.tree.full_graph import TreePostGraph, TreeQueryGraph
from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import CachePlane
from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import LaneLayout
from vllm_ascend.worker.v2.spec_decode.tree.transport import compact_context


def _build_plan(
    parents_rows,
    depths_rows,
    counts_rows,
    prefixes,
    max_depth,
    *,
    device="npu",
):
    num_reqs = len(parents_rows)
    budget = len(parents_rows[0])
    width = budget + 1
    qsl_list = [i * width for i in range(num_reqs + 1)]
    n = qsl_list[-1]
    qsl = torch.tensor(qsl_list, dtype=torch.int32, device=device)
    owners = torch.arange(n, device=device) // width
    local = torch.arange(n, device=device) % width
    parents = torch.tensor(parents_rows, dtype=torch.int32, device=device)
    depths_in = torch.tensor(depths_rows, dtype=torch.int32, device=device)
    counts = torch.tensor(counts_rows, dtype=torch.int32, device=device)
    prefix = torch.tensor(prefixes, dtype=torch.int64, device=device)
    start = prefix[owners]
    ancestors, _, depths, _, parent = build_ancestors(parents, depths_in, counts, owners, qsl, max_depth)
    plan = dict(
        n=n,
        n_req=num_reqs,
        max_q=max_depth + 1,
        req_cu=tuple(qsl_list),
        mixed=False,
        linear_lengths=None,
        req_ids=owners,
        query_start_loc=qsl,
        local=local,
        prefix=prefix,
        start=start,
        depths=depths,
        ancestors=ancestors,
        parent=parent,
        counts=counts,
        width=width,
        publish=[publish_packed],
        records=[],
        rings=[],
    )
    layout = empty_layout(num_reqs, budget, device=device)
    layout.parents.copy_(parents)
    layout.depths.copy_(depths_in)
    layout.num_nodes.copy_(counts)
    return plan, layout


def _make_nonconsecutive_tree(budget, *, depth_two_node=None):
    """Build a tree where node 2 is depth 1 and ``depth_two_node`` is its child at depth 2."""
    child = budget if depth_two_node is None else depth_two_node
    parents = [0] * budget
    depths = [1] * budget
    parents[child - 1] = 2
    depths[child - 1] = 2
    return parents, depths, [2, child]


def test_lane_layout_enforces_64_row_limit():
    """The target A5 packed scratch layout must never relax its 64-row limit."""
    layout = LaneLayout(128, 64)
    assert layout.stride == 64
    with pytest.raises(ValueError, match="fit within one storage page|64"):
        LaneLayout(128, 65)
    with pytest.raises(ValueError, match="fit within one storage page|64"):
        LaneLayout(128, 129)


@pytest.mark.parametrize(
    ("budget", "storage_bs", "ratio", "graph_mode"),
    [
        (3, 16, 1, CUDAGraphMode.FULL),
        (7, 16, 1, CUDAGraphMode.NONE),
        (15, 32, 1, CUDAGraphMode.FULL),
        (15, 32, 2, CUDAGraphMode.FULL),
        (32, 64, 1, CUDAGraphMode.PIECEWISE),
        (63, 64, 1, CUDAGraphMode.FULL),
    ],
)
def test_accepted_path_packed_commit_and_query_compaction(budget, storage_bs, ratio, graph_mode):
    """Compare packed KV commit, C2 ring and overlapping query compaction vs snapshots."""
    device = "npu"
    full = graph_mode == CUDAGraphMode.FULL
    width = budget + 1
    prefix = 7
    max_depth = 7
    accepted_tail = budget if full else max(3, budget - 1)
    parents, depths, accepted_nodes = _make_nonconsecutive_tree(budget, depth_two_node=accepted_tail)
    path = accepted_nodes + [-1] * (max_depth - len(accepted_nodes))

    plan, layout = _build_plan([parents], [depths], [budget], [prefix], max_depth, device=device)
    row_bytes = 64
    history_pages = 3
    scratch_base = history_pages + 1
    total_pages = scratch_base + 2
    # Page 0 is null; history pages are 1..history_pages in reverse order to test page boundaries.
    block_ids = list(range(history_pages, 0, -1))
    block_table = torch.tensor([block_ids], dtype=torch.int32, device=device)

    cache_snapshot = torch.full((total_pages, storage_bs, row_bytes), 0x5A, dtype=torch.uint8)
    for local_node in range(width):
        cache_snapshot[scratch_base, local_node] = torch.arange(row_bytes, dtype=torch.uint8) ^ (local_node + 1)
    cache = cache_snapshot.clone().to(device)
    alloc = allocate_a5_scratch_plane(plan, cache, storage_bs, scratch_base)
    plane = CachePlane(cache, block_table, ratio=ratio, rows=storage_bs, scratch_base=scratch_base, folded=False)
    plan["records"].append((plane, alloc))

    # C2 ring snapshot with wraparound across ring_rows=4.
    ring_rows, ring_width = 4, 8
    ring_snapshot = torch.full((2, ring_rows, ring_width), -99.0, dtype=torch.float32)
    ring = ring_snapshot.clone().to(device)
    proj_snapshot = torch.arange(width * ring_width, dtype=torch.float32).view(width, ring_width)
    projected = proj_snapshot.to(device)
    ring_blocks = torch.tensor([1], dtype=torch.int32, device=device)
    plan["rings"].append((ring, projected, ring_blocks))

    head_dim = 128
    hidden_snapshot = torch.arange(width, dtype=torch.float32)[:, None].repeat(1, head_dim)
    aux_snapshot = -hidden_snapshot - 1
    graph_hidden, graph_aux = hidden_snapshot.to(device), aux_snapshot.to(device)
    hidden = graph_hidden if full else graph_hidden.clone()
    aux = graph_aux if full else graph_aux.clone()
    positions_snapshot = 100 + 3 * torch.arange(width, dtype=torch.int64)
    positions = positions_snapshot.to(device)
    plan["positions"] = positions

    path_t = torch.tensor([path], dtype=torch.int64, device=device)
    num_sampled = torch.tensor([len(accepted_nodes) + 1], dtype=torch.int32, device=device)
    acceptance = TreeAcceptance.from_path(path_t, num_sampled)

    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=width,
        query_start_loc=plan["query_start_loc"],
        positions=positions,
        tree_layout=layout,
        tree_plan=plan,
        tree_acceptance=acceptance,
    )
    if full:
        capture_stream = torch.npu.Stream()
        capture_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(capture_stream):
            post = TreePostGraph(plan, capture_stream)
            query = TreeQueryGraph(plan, post, [hidden, aux], positions, capture_stream)
        torch.npu.current_stream().wait_stream(capture_stream)
        batch.tree_graph = SimpleNamespace(post=post, query=query)

    commit_verified(batch, acceptance)
    compact_context(batch, hidden, [aux])

    expected_cache = cache_snapshot.clone()
    expected_ring = ring_snapshot.clone()
    expected_hidden = hidden_snapshot.clone()
    expected_aux = aux_snapshot.clone()
    expected_positions = positions_snapshot.clone()

    for depth_idx, node in enumerate([0, *accepted_nodes]):
        pos = prefix + depth_idx
        if (pos + 1) % ratio == 0:
            hist_pos = (pos + 1) // ratio - 1
            col, row = divmod(hist_pos, storage_bs)
            dst_page = block_ids[col]
            expected_cache[dst_page, row] = cache_snapshot[scratch_base, node]
        expected_ring[1, pos % ring_rows] = proj_snapshot[node]
        if depth_idx > 0:
            expected_hidden[depth_idx] = hidden_snapshot[node]
            expected_aux[depth_idx] = aux_snapshot[node]
            expected_positions[depth_idx] = positions_snapshot[0] + depth_idx

    for actual, expected in (
        (cache, expected_cache),
        (ring, expected_ring),
        (hidden, expected_hidden),
        (aux, expected_aux),
        (positions, expected_positions),
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if not full:
        torch.testing.assert_close(graph_hidden.cpu(), hidden_snapshot, rtol=0, atol=0)
        torch.testing.assert_close(graph_aux.cpu(), aux_snapshot, rtol=0, atol=0)


def test_folded_plane_copies_only_64_key_and_4_scale_bytes():
    """Accepted folded rows must never overwrite any of the other 7 sibling slots."""
    device = "npu"
    budget, storage_bs, ratio, max_depth = 7, 16, 1, 7
    prefix = 6  # Crosses folded group boundary (row 6, 7 in group 0; row 8 in group 1).
    parents, depths, accepted_nodes = _make_nonconsecutive_tree(budget, depth_two_node=5)
    plan, layout = _build_plan([parents], [depths], [budget], [prefix], max_depth, device=device)

    history_pages = 2
    scratch_base = history_pages + 1
    total_pages = scratch_base + 1
    block_ids = [2, 1]
    block_table = torch.tensor([block_ids], dtype=torch.int32, device=device)

    # Native folded layout: [8 * 64 key bytes | 8 * 4 scale bytes] == 544 bytes.
    cache_snapshot = torch.full((total_pages, storage_bs // 8, 544), 0xEE, dtype=torch.uint8)
    for row in range(storage_bs):
        grp, sub = divmod(row, 8)
        cache_snapshot[scratch_base, grp, sub * 64 : (sub + 1) * 64] = (row * 3 + 1) & 0xFF
        cache_snapshot[scratch_base, grp, 512 + sub * 4 : 512 + (sub + 1) * 4] = (row * 7 + 5) & 0xFF
    cache = cache_snapshot.clone().to(device)
    alloc = allocate_a5_scratch_plane(plan, cache, storage_bs, scratch_base)
    plane = CachePlane(cache, block_table, ratio=ratio, rows=storage_bs, scratch_base=scratch_base, folded=True)
    plan["records"].append((plane, alloc))

    path = accepted_nodes + [-1] * (max_depth - len(accepted_nodes))
    acceptance = TreeAcceptance.from_path(
        torch.tensor([path], dtype=torch.int64, device=device),
        torch.tensor([len(accepted_nodes) + 1], dtype=torch.int32, device=device),
    )
    batch = SimpleNamespace(tree_plan=plan, tree_layout=layout, tree_graph=None)
    commit_verified(batch, acceptance)

    expected = cache_snapshot.clone()
    for depth_idx, node in enumerate([0, *accepted_nodes]):
        col, dst_row = divmod(prefix + depth_idx, storage_bs)
        dst_page = block_ids[col]
        src_grp, src_sub = divmod(node, 8)
        dst_grp, dst_sub = divmod(dst_row, 8)
        expected[dst_page, dst_grp, dst_sub * 64 : (dst_sub + 1) * 64] = cache_snapshot[
            scratch_base, src_grp, src_sub * 64 : (src_sub + 1) * 64
        ]
        expected[dst_page, dst_grp, 512 + dst_sub * 4 : 512 + (dst_sub + 1) * 4] = cache_snapshot[
            scratch_base, src_grp, 512 + src_sub * 4 : 512 + (src_sub + 1) * 4
        ]
    torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)


def test_page_boundary_inactive_request_and_ring_wraparound():
    """Verify multi-request isolation, page boundary crossing and ring suffix overwrite."""
    device = "npu"
    budget, storage_bs, max_depth = 7, 16, 7
    width = budget + 1
    p0, d0, acc0 = _make_nonconsecutive_tree(budget, depth_two_node=6)
    p1, d1, _ = _make_nonconsecutive_tree(budget, depth_two_node=5)
    # Request 0 crosses page boundary 15 -> 16; request 1 is inactive and must not move.
    plan, layout = _build_plan([p0, p1], [d0, d1], [budget, budget], [14, 14], max_depth, device=device)

    block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
    scratch_base = 5
    cache_snapshot = torch.full((7, storage_bs, 32), 0x33, dtype=torch.uint8)
    cache = cache_snapshot.clone().to(device)
    alloc = allocate_a5_scratch_plane(plan, cache, storage_bs, scratch_base)
    for req in range(2):
        alloc_page = alloc.req_pages_cpu[req]
        off = alloc.req_lane_offsets_cpu[req]
        for node in range(width):
            cache_snapshot[alloc_page, off + node] = (req * 32 + node + 1) & 0xFF
    cache.copy_(cache_snapshot.to(device))
    plan["records"].append((CachePlane(cache, block_table, ratio=1, rows=storage_bs, scratch_base=scratch_base), alloc))

    ring_rows, ring_width = 2, 4
    ring_snapshot = torch.full((3, ring_rows, ring_width), -77.0, dtype=torch.float32)
    ring = ring_snapshot.clone().to(device)
    proj_snapshot = torch.arange(2 * width * ring_width, dtype=torch.float32).view(2 * width, ring_width)
    projected = proj_snapshot.to(device)
    plan["rings"].append((ring, projected, torch.tensor([1, 2], dtype=torch.int32, device=device)))

    hidden_snapshot = torch.arange(2 * width * 16, dtype=torch.float32).view(2 * width, 16)
    hidden = hidden_snapshot.clone().to(device)
    positions_snapshot = 200 + 2 * torch.arange(2 * width, dtype=torch.int64)
    positions = positions_snapshot.to(device)

    paths = torch.tensor(
        [acc0 + [-1] * (max_depth - len(acc0)), [2, 5] + [-1] * (max_depth - 2)],
        dtype=torch.int64,
        device=device,
    )
    # Request 1 has num_sampled=0 -> inactive.
    acceptance = TreeAcceptance.from_path(paths, torch.tensor([len(acc0) + 1, 0], dtype=torch.int32, device=device))
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=2 * width,
        query_start_loc=plan["query_start_loc"],
        positions=positions,
        tree_layout=layout,
        tree_plan=plan,
        tree_acceptance=acceptance,
        tree_graph=None,
    )
    commit_verified(batch, acceptance)
    compact_context(batch, hidden, [])

    expected_cache = cache_snapshot.clone()
    expected_ring = ring_snapshot.clone()
    expected_hidden = hidden_snapshot.clone()
    expected_pos = positions_snapshot.clone()
    for depth_idx, node in enumerate([0, *acc0]):
        col, row = divmod(14 + depth_idx, storage_bs)
        expected_cache[block_table[0, col].item(), row] = cache_snapshot[scratch_base, node]
        if depth_idx > 0:
            expected_hidden[depth_idx] = hidden_snapshot[node]
            expected_pos[depth_idx] = positions_snapshot[0] + depth_idx
    # Only the most recent ring_rows=2 entries (depths 1 and 2) survive in ring page 1.
    for depth_idx in (1, 2):
        expected_ring[1, (14 + depth_idx) % ring_rows] = proj_snapshot[acc0[depth_idx - 1]]

    torch.testing.assert_close(cache.cpu(), expected_cache, rtol=0, atol=0)
    torch.testing.assert_close(ring.cpu(), expected_ring, rtol=0, atol=0)
    torch.testing.assert_close(hidden.cpu(), expected_hidden, rtol=0, atol=0)
    torch.testing.assert_close(positions.cpu(), expected_pos, rtol=0, atol=0)
