# SPDX-License-Identifier: Apache-2.0
"""Exact candidate transport and merge through the shared public NPU APIs."""

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import (
    local_to_global,
    merge_topk_candidates,
)
from vllm_ascend.ops.triton.sharded_indexer import merge_packed_candidates, pack_local_candidates


@pytest.mark.parametrize(
    "world,rows,topk,local_k,dtype,local_rank,ties",
    [
        (1, 1, 2048, 2048, torch.bfloat16, 0, False),
        (3, 17, 31, 33, torch.float32, None, False),
        (16, 8, 2048, 2048, torch.bfloat16, 0, True),
        (16, 8, 2048, 2048, torch.float32, 8, False),
        (16, 48, 2048, 2048, torch.float32, 15, False),
        (17, 49, 2048, 2048, torch.bfloat16, 16, False),
        (8, 65, 2048, 2051, torch.float32, None, False),
        # M3 TopK16 reuses the same oracle, packing and changed-input graph checks.
        (1, 2, 16, 16, torch.float32, 0, True),
        (2, 17, 16, 16, torch.float32, None, True),
        (2, 17, 16, 16, torch.bfloat16, 1, False),
        (4, 48, 16, 16, torch.float32, None, False),
        (4, 48, 16, 16, torch.bfloat16, 2, True),
        # Cover ties on the unsorted and presorted merge paths.
        (3, 17, 31, 33, torch.float32, None, True),
        (8, 128, 2048, 2048, torch.bfloat16, 7, True),
        (17, 49, 2048, 2048, torch.bfloat16, 16, True),
    ],
)
def test_candidate_pipeline_and_changed_graph_inputs(world, rows, topk, local_k, dtype, local_rank, ties):
    _check_candidate_pipeline(world, rows, topk, local_k, dtype, local_rank, ties)


def test_bounded_bf16_pack_and_owner_merge_replay():
    """Exercise bounded packing and DCP16 owner selection in the same graph."""
    _check_candidate_pipeline(16, 8, 2048, 2048, torch.bfloat16, 0, True, max_local_tokens=1 << 14)


def _check_candidate_pipeline(world, rows, topk, local_k, dtype, local_rank, ties, max_local_tokens=None):
    torch.npu.set_device(0)
    interleave = 768
    generator = torch.Generator().manual_seed(20883)
    if max_local_tokens is None:
        ids = torch.randint(0, 131072, (world, rows, 1, local_k), dtype=torch.int32, generator=generator)
    else:
        # Unique local IDs, including the largest representable ID, in unsorted order.
        local = torch.arange(max_local_tokens - local_k, max_local_tokens, dtype=torch.int32)
        ids = local[torch.randperm(local_k, generator=generator)].repeat(world, rows, 1, 1)
    scores = torch.randn(ids.shape, generator=generator).to(dtype)
    if ties:
        scores.fill_(1)
    ids[:, 0] = -1
    if rows > 1:
        ids[1::3, 1] = -1
    scores[..., :5] = torch.tensor([torch.nan, torch.inf, -torch.inf, 0.0, -0.0], dtype=dtype)
    if dtype == torch.float32:
        scores[..., 5:7] = torch.tensor([1.0, torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))])
    if max_local_tokens is None:
        device_ids = torch.stack((ids, ids), -1).npu()[..., 0]
        device_scores = torch.stack((scores, scores), -1).npu()[..., 1]
    else:
        device_ids, device_scores = ids.npu(), scores.npu()
    storage = torch.full((rows + 2, 1, topk), -123, dtype=torch.int32, device="npu")
    result = storage[1:-1]
    presorted = topk == 2048 and local_k <= 2048

    def run():
        packed = torch.cat(
            [
                pack_local_candidates(
                    device_ids[r],
                    device_scores[r],
                    world,
                    r,
                    interleave,
                    sort_candidates=presorted,
                    fuse_sort=local_rank is not None,
                    max_local_tokens=max_local_tokens,
                )
                for r in range(world)
            ],
            0,
        )
        return merge_packed_candidates(
            packed,
            rows,
            world,
            topk,
            local_rank=local_rank,
            interleave=interleave,
            out=result,
            presorted=presorted,
            owner_sharded=local_rank is not None,
        )

    def expected():
        global_ids = torch.cat([local_to_global(ids[r], world, r, interleave) for r in range(world)], -1)
        return merge_topk_candidates(
            global_ids,
            torch.cat(list(scores.float()), -1),
            topk,
            local_rank=local_rank,
            world_size=world,
            interleave=interleave,
        )

    for _ in range(3):
        run()
    assert torch.equal(result.cpu(), expected())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for invalid in (False, True):
        if invalid:
            ids.fill_(-1)
        else:
            ids.copy_(ids.flip(-1))
            if rows > 1:
                ids[0, 1] = -1
            scores[0].fill_(100)
        device_ids.copy_(ids)
        device_scores.copy_(scores)
        graph.replay()
        assert torch.equal(result.cpu(), expected())
        assert (storage[[0, -1]].cpu() == -123).all()
    graph.reset()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("world,rows", [(8, 128), (16, 48)])
def test_sorted_pack_preserves_score_bits_at_local_id_limit(dtype, world, rows):
    torch.npu.set_device(0)
    k, rank, interleave = 2048, world - 1, 768
    ids = torch.arange(k, dtype=torch.int32).repeat(rows, 1).view(rows, 1, k)
    # Exercise the supported local-ID limit and its mapped global ID.
    ids[..., -1] = (1 << 20) - 1
    scores = torch.randn(ids.shape).to(dtype)
    scores[..., :7] = torch.tensor([torch.nan, torch.inf, -torch.inf, 0.0, -0.0, 1.0, -1.0], dtype=dtype)
    valid = (ids >= 0) & scores.isfinite()
    values = torch.where(valid, scores.float(), -torch.inf)
    mapped = torch.where(valid, local_to_global(ids, world, rank, interleave), -1)
    by_id = torch.where(valid, ids, torch.iinfo(torch.int32).max).argsort(stable=True)
    order = by_id.gather(-1, values.gather(-1, by_id).argsort(descending=True, stable=True))
    expected = torch.stack((mapped.gather(-1, order), values.gather(-1, order).contiguous().view(torch.int32)), -1)[
        :, 0
    ]
    actual = pack_local_candidates(
        ids.npu(), scores.npu(), world, rank, interleave, sort_candidates=True, fuse_sort=True
    )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("sort_candidates,fuse_sort", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pack_skips_empty_local_prefix_and_padding(sort_candidates, fuse_sort, dtype):
    # All raw slots look valid, including the empty prefix between two live rows.
    torch.npu.set_device(0)
    rows, k = 128, 2048
    ids = torch.arange(k, dtype=torch.int32).repeat(rows, 1).view(rows, 1, k)
    scores = (k - ids).to(dtype)
    visible = torch.zeros(rows, dtype=torch.int32)
    visible[[0, 2]] = k
    device_ids, device_scores, device_visible = ids.npu(), scores.npu(), visible.npu()

    def run():
        return pack_local_candidates(
            device_ids,
            device_scores,
            8,
            0,
            768,
            sort_candidates=sort_candidates,
            fuse_sort=fuse_sort,
            visible_lengths=device_visible,
        )

    def check(packed):
        live = visible[:, None] > 0
        expected_ids = torch.where(live, local_to_global(ids[:, 0], 8, 0, 768), -1)
        expected_scores = torch.where(live, scores[:, 0].float(), -torch.inf)
        assert torch.equal(packed.cpu(), torch.stack((expected_ids, expected_scores.view(torch.int32)), -1))

    for _ in range(3):
        packed = run()
    check(packed)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    # Formerly live rows become padding, and previously skipped rows become
    # live. Raw candidate buffers stay poisoned with plausible data throughout.
    for active_rows in ([1, 3, rows - 1], [], [0, 2]):
        visible.zero_()
        visible[active_rows] = k
        device_visible.copy_(visible)
        graph.replay()
        check(captured)
    graph.reset()


def test_bf16_candidates_pack_and_global_topk_match_reference():
    world, rows, topk, interleave = 8, 2, 16, 768
    packed, ids, values = [], [], []
    for rank in range(world):
        local = (torch.arange(topk, dtype=torch.int32) * 769).reshape(1, 1, topk).expand(rows, 1, topk).clone()
        scores = ((torch.arange(topk, dtype=torch.float32) * 3 + rank) % 7).to(torch.bfloat16)
        scores = scores.reshape(1, 1, topk).expand(rows, 1, topk).clone()
        local[1, :, topk // 2 :] = -1
        scores[1, :, topk // 2 :] = -torch.inf
        packed.append(pack_local_candidates(local.npu(), scores.npu(), world, rank, interleave))
        ids.append(local_to_global(local, world, rank, interleave))
        values.append(scores.float())
    result = merge_packed_candidates(torch.cat(packed, dim=0), rows, world, topk)
    expected = merge_topk_candidates(torch.cat(ids, dim=-1), torch.cat(values, dim=-1), topk)
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize(
    "world,owner,peers",
    [
        (8, 7, (1,)),
        (16, 15, (1,)),
        (24, 1, (0, 23)),  # Both ends of the 24-bit mask.
        (25, 1, (0, 24)),  # Extending the FP32 mask would lose bit 0.
    ],
)
def test_owner_prefix_replay_uses_peer_activated_after_capture(world, owner, peers):
    torch.npu.set_device(0)
    topk, interleave = 2048, 768
    candidates_per_peer = topk // len(peers)
    shape = (world, 1, 1, topk)
    ids = torch.full(shape, -1, dtype=torch.int32)
    scores = torch.full(shape, -torch.inf, dtype=torch.float32)
    candidate_ids = torch.arange(topk, dtype=torch.int32)
    ids[owner, 0, 0].copy_(candidate_ids)
    scores[owner].fill_(1.0)
    device_ids = ids.npu()
    device_scores = scores.npu()
    out = torch.empty((1, 1, topk), dtype=torch.int32, device="npu")

    def run():
        packed = torch.cat(
            [
                pack_local_candidates(
                    device_ids[rank],
                    device_scores[rank],
                    world,
                    rank,
                    interleave,
                    sort_candidates=True,
                    fuse_sort=True,
                )
                for rank in range(world)
            ],
            dim=0,
        )
        return merge_packed_candidates(
            packed,
            1,
            world,
            topk,
            local_rank=owner,
            interleave=interleave,
            out=out,
            presorted=True,
            owner_sharded=True,
        )

    def check(expected_count):
        mapped = torch.cat([local_to_global(ids[rank], world, rank, interleave) for rank in range(world)], dim=-1)
        reference = merge_topk_candidates(
            mapped,
            torch.cat(list(scores), dim=-1),
            topk,
            local_rank=owner,
            world_size=world,
            interleave=interleave,
        )
        actual = out.cpu()
        assert (reference >= 0).sum().item() == expected_count
        assert torch.equal(actual, reference)

    for _ in range(3):
        run()
    check(topk)
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            run()

        # Every activated peer is needed to displace all owner candidates.
        for peer in peers:
            ids[peer, 0, 0, :candidates_per_peer].copy_(candidate_ids[:candidates_per_peer])
            scores[peer, 0, 0, :candidates_per_peer] = 2.0
        device_ids.copy_(ids)
        device_scores.copy_(scores)
        graph.replay()
        check(0)

        for peer in peers:
            ids[peer].fill_(-1)
            scores[peer].fill_(-torch.inf)
        device_ids.copy_(ids)
        device_scores.copy_(scores)
        graph.replay()
        check(topk)
    finally:
        graph.reset()


def test_owner_prefix_crosses_partial_and_full_tiles():
    """Exercise zero, partial and all-better peer tiles, including the final tile."""
    torch.npu.set_device(0)
    world, rows, topk, interleave = 16, 8, 2048, 768
    shape = (world, rows, topk)
    ids = torch.full(shape, -1, dtype=torch.int32)
    scores = torch.full(shape, -torch.inf, dtype=torch.float32)
    local = torch.arange(topk, dtype=torch.int32)
    owner, peer = 15, 0
    ids[owner] = local_to_global(local, world, owner, interleave)
    scores[owner].fill_(1.0)
    ids[peer] = local_to_global(local, world, peer, interleave)
    ahead = torch.tensor([0, 1, 127, 128, 129, 1920, 2047, 2048])
    scores[peer] = torch.where(local < ahead[:, None], 2.0, 0.0)
    packed = torch.stack((ids, scores.view(torch.int32)), dim=-1).reshape(world * rows, topk, 2).npu()
    actual = merge_packed_candidates(
        packed, rows, world, topk, local_rank=owner, interleave=interleave, presorted=True, owner_sharded=True
    )
    expected = torch.where(local < topk - ahead[:, None], local, -1)
    assert torch.equal(actual.cpu()[:, 0], expected)
