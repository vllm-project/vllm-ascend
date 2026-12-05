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
        (2, 5, 1, 1, torch.float32, 0, False),
        (3, 5, 7, 9, torch.bfloat16, 1, True),
        (3, 7, 31, 33, torch.float32, 2, False),
        (2, 5, 65, 33, torch.float32, 1, True),
        (4, 3, 513, 513, torch.float32, 3, False),
        # Sub-2048 compare/exchange loops must preserve every vector chunk.
        (4, 3, 512, 512, torch.float32, None, False),
        (4, 3, 513, 513, torch.float32, None, False),
        (8, 3, 513, 513, torch.bfloat16, None, True),
        (4, 3, 1024, 1024, torch.float32, None, False),
        (8, 3, 1024, 1024, torch.bfloat16, None, True),
        (4, 5, 1536, 1536, torch.bfloat16, 2, True),
        (3, 3, 2051, 2053, torch.float32, 1, False),
        (3, 3, 1, 2053, torch.float32, 1, False),
        (3, 3, 7, 2053, torch.float32, 1, False),
        (3, 3, 4097, 4099, torch.bfloat16, 2, True),
        (3, 3, 2051, 2053, torch.float32, None, True),
        (1, 1, 2048, 2048, torch.bfloat16, 0, False),
        (3, 17, 31, 33, torch.float32, None, False),
        (16, 48, 2048, 2048, torch.float32, 15, False),
        (17, 49, 2048, 2048, torch.bfloat16, 16, False),
        (8, 65, 2048, 2051, torch.float32, None, False),
        (2, 3, 2047, 2047, torch.float32, None, False),
        (2, 3, 2048, 2049, torch.bfloat16, 1, True),
        (2, 3, 2049, 2048, torch.float32, None, True),
        (2, 3, 512, 2051, torch.float32, 0, False),
        (2, 3, 4096, 4096, torch.bfloat16, None, False),
        # Large native gathers retain exact ordering and graph replay behavior.
        (4, 3, 16384, 16384, torch.float32, None, False),
        (8, 3, 8193, 8193, torch.float32, 0, False),
        (8, 3, 2051, 2051, torch.float32, 7, False),
        (8, 3, 4096, 4096, torch.float32, 7, False),
        (8, 3, 4097, 4097, torch.bfloat16, 7, True),
        # Cover ties in both global and owner-prefix selection.
        (3, 17, 31, 33, torch.float32, None, True),
        (2, 3, 512, 512, torch.float32, 1, True),
        (8, 128, 2048, 2048, torch.bfloat16, 7, True),
        (17, 49, 2048, 2048, torch.bfloat16, 16, True),
    ],
)
@pytest.mark.parametrize("presorted", [False, True])
def test_candidate_pipeline_and_changed_graph_inputs(world, rows, topk, local_k, dtype, local_rank, ties, presorted):
    torch.npu.set_device(0)
    interleave = 768
    generator = torch.Generator().manual_seed(20883)
    ids = torch.randint(0, 131072, (world, rows, 1, local_k), dtype=torch.int32, generator=generator)
    scores = torch.randn(ids.shape, generator=generator).to(dtype)
    if ties:
        scores.fill_(1)
    ids[:, 0] = -1
    special = torch.tensor([torch.nan, torch.inf, -torch.inf, 0.0, -0.0], dtype=dtype)
    if local_k >= 5:
        scores[..., :5] = special
    if dtype == torch.float32 and local_k >= 7:
        scores[..., 5:7] = torch.tensor([1.0, torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))])
    device_ids = torch.stack((ids, ids), -1).npu()[..., 0]
    device_scores = torch.stack((scores, scores), -1).npu()[..., 1]
    storage = torch.full((rows + 2, 1, topk), -123, dtype=torch.int32, device="npu")
    result = storage[1:-1]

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
    actual = pack_local_candidates(ids.npu(), scores.npu(), world, rank, interleave, sort_candidates=True)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("sort_candidates", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("k", [512, 2048, 2051])
def test_pack_skips_empty_local_prefix_and_padding(sort_candidates, dtype, k):
    # All raw slots look valid, including the empty prefix between two live rows.
    torch.npu.set_device(0)
    rows = 128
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


@pytest.mark.parametrize("local_rank", [None, 0])
@pytest.mark.parametrize("world,local_k,topk", [(1, 2053, 2051), (3, 2053, 2051), (8, 10241, 10240)])
@pytest.mark.parametrize("id_base", [1 << 24, (1 << 30) - 1024])
def test_native_merge_preserves_large_int32_ids(local_rank, world, local_k, topk, id_base):
    torch.npu.set_device(0)
    # Wide inputs cover native gather/finalization as well as fused gathering.
    ids = (torch.arange(local_k, dtype=torch.int32) + id_base).flip(0).view(1, 1, local_k)
    ids[..., :6] = torch.tensor(
        [torch.iinfo(torch.int32).max, -1, 0, (1 << 30) + 1, 1 << 30, (1 << 30) - 1], dtype=torch.int32
    )
    scores = torch.ones(ids.shape, dtype=torch.float32)
    scores[..., 0] = 2.0
    scores[..., 1] = torch.nan
    packed = pack_local_candidates(ids.npu(), scores.npu(), 1, 0, 1)
    actual = merge_packed_candidates(packed.repeat(world, 1, 1), 1, world, topk, local_rank=local_rank)
    expected = merge_topk_candidates(
        ids.repeat(1, 1, world), scores.repeat(1, 1, world), topk, local_rank=local_rank, world_size=world
    )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("k", [2049, 2051, 4095, 8193])
def test_native_merge_repeated_owner_compaction_and_padding(k):
    torch.npu.set_device(0)
    world, rows, interleave = 2, 16, 768
    generator = torch.Generator().manual_seed(1799)
    ids = torch.rand((world, rows, 1, k), generator=generator).argsort(-1).int()
    scores = torch.randn(ids.shape, generator=generator)
    ids[..., ::31] = -1
    scores[:, 0] = 1.0
    scores[:, -1] = torch.nan
    scores[..., :5] = torch.tensor([torch.nan, -torch.inf, torch.inf, 0.0, -0.0])
    packed = torch.cat(
        [pack_local_candidates(ids[r].npu(), scores[r].npu(), world, r, interleave) for r in range(world)]
    )
    output = torch.empty((rows, 1, k), dtype=torch.int32, device="npu")
    for rank in range(world):
        expected = merge_topk_candidates(
            torch.cat([local_to_global(ids[r], world, r, interleave) for r in range(world)], -1),
            torch.cat(list(scores), -1),
            k,
            local_rank=rank,
            world_size=world,
            interleave=interleave,
        )

        def run(rank=rank):
            return merge_packed_candidates(packed, rows, world, k, local_rank=rank, interleave=interleave, out=output)

        for _ in range(3):
            run()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(20):
                run()
        for _ in range(3):
            output.fill_(123456)
            graph.replay()
            assert torch.equal(output.cpu(), expected)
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


@pytest.mark.parametrize("topk", [31, 2051])
@pytest.mark.parametrize("local_rank", [None, 1])
def test_unsorted_candidates_with_mixed_owners(topk, local_rank):
    torch.npu.set_device(0)
    world, rows, interleave = 3, 3, 7
    generator = torch.Generator().manual_seed(513)
    ids = torch.randint(0, 1 << 20, (world, rows, 1, topk), dtype=torch.int32, generator=generator)
    scores = torch.randint(-2, 3, ids.shape, generator=generator).float()
    scores[..., ::7] = torch.nan
    packed = torch.stack(
        [pack_local_candidates(ids[r].npu(), scores[r].npu(), world, r, interleave) for r in range(world)]
    )
    # Source rank and ID ownership are independent in the general merge API.
    packed = packed.roll(1, 0).flatten(0, 1)
    actual = merge_packed_candidates(packed, rows, world, topk, local_rank=local_rank, interleave=interleave)
    global_ids = torch.cat([local_to_global(ids[r], world, r, interleave) for r in range(world)], -1)
    expected = merge_topk_candidates(
        global_ids,
        torch.cat(list(scores), -1),
        topk,
        local_rank=local_rank,
        world_size=world,
        interleave=interleave,
    )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("topk", [31, 2051])
@pytest.mark.parametrize("local_rank", [None, 1])
@pytest.mark.parametrize("local_k", [1, 3, 7])
def test_output_padding_beyond_candidate_count(topk, local_rank, local_k):
    torch.npu.set_device(0)
    world, rows = 3, 2
    ids = torch.arange(local_k, dtype=torch.int32).expand(rows, 1, local_k).clone()
    scores = ids.float()
    packed = torch.cat(
        [pack_local_candidates(ids.npu(), scores.npu(), world, r, 1, sort_candidates=True) for r in range(world)]
    )
    actual = merge_packed_candidates(
        packed, rows, world, topk, local_rank=local_rank, presorted=True, owner_sharded=True
    )
    selected = merge_topk_candidates(
        torch.cat([local_to_global(ids, world, r, 1) for r in range(world)], -1),
        torch.cat([scores] * world, -1),
        topk,
        local_rank=local_rank,
        world_size=world,
    )
    expected = torch.full((rows, 1, topk), -1, dtype=torch.int32)
    expected[..., : selected.shape[-1]] = selected
    assert torch.equal(actual.cpu(), expected)
