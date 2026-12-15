# SPDX-License-Identifier: Apache-2.0
"""DCP candidate collective boundaries and shared-index coordinate contracts."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.context_parallel import kimi_qli
from vllm_ascend.attention.context_parallel import sharded_indexer as indexer


@pytest.mark.parametrize("rows,expected_tiles", [(0, []), (1, [1]), (256, [256]), (257, [256, 1])])
@pytest.mark.parametrize("return_local", [False, True])
def test_distributed_topk_collective_boundaries(monkeypatch, rows, expected_tiles, return_local):
    ops: Any = ModuleType("vllm_ascend.ops.triton.sharded_indexer")
    ops.MAX_FUSED_TOPK = 2048
    ops.pack_local_candidates = Mock(side_effect=lambda ids, scores, *args, **kwargs: ids)

    def merge(packed, count, world, topk, *, out, **kwargs):
        out.copy_(packed[:count])

    ops.merge_packed_candidates = Mock(side_effect=merge)
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    monkeypatch.setattr(indexer, "MAX_GATHERED_CANDIDATE_BYTES", 1)
    ids = torch.arange(rows * 7, dtype=torch.int32).reshape(rows, 1, 7)
    gather = Mock(side_effect=lambda packed, dim: torch.cat((packed, packed), dim))
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=gather)
    actual = indexer.distributed_topk(ids, ids.float(), group, 7, 128, return_local=return_local)
    assert torch.equal(actual, ids)
    assert [call.args[0].shape[0] for call in gather.call_args_list] == expected_tiles
    assert ops.merge_packed_candidates.call_count == len(expected_tiles)
    for call in ops.merge_packed_candidates.call_args_list:
        assert call.kwargs["local_rank"] == (1 if return_local else None)


@pytest.mark.parametrize("world,expected", [(8, 2048), (16, 1024)])
def test_candidate_memory_budget(world, expected):
    assert indexer.gathered_candidate_row_tile(4096, world, 2048) == expected


@pytest.mark.parametrize("rank", [0, 3])
def test_kimi_qli_local_visibility_matches_token_ownership(rank):
    global_lengths = torch.tensor([31, 99, 23], dtype=torch.int32)
    bounds = torch.tensor([0, 3, 3, 7], dtype=torch.int32)
    world, interleave = 4, 8

    def local_size(length):
        return sum((pos // interleave) % world == rank for pos in range(length))

    local_lengths = torch.tensor([local_size(n) for n in global_lengths.tolist()], dtype=torch.int32)
    actual = kimi_qli.dcp_visible_lengths(9, bounds, local_lengths, global_lengths, world, rank, interleave)
    expected = [local_size(29 + row) for row in range(3)] + [local_size(17 + row) for row in range(3, 7)] + [0, 0]
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.int32))


def test_kimi_qli_prefix_tiles_keep_physical_pages_and_mask_unwritten_slots(monkeypatch):
    rows, topk = 67, 4
    key = torch.empty(7, 128, 1, 128)[::2]
    key_scale = torch.empty(7, 128, 1)[::2]
    query = torch.empty(rows, 64, 128)
    weights = torch.empty(rows, 64)
    visible = torch.full((rows, 1), 2, dtype=torch.int32)
    visible[[1, 64, 65, 66]] = 0
    visible[2] = 5
    bounds = torch.tensor([0, 1, 1, 65], dtype=torch.int32)
    table = torch.tensor([[2, 3], [1, 0], [3, 2]], dtype=torch.int32)

    def select(query, actual_key, weights, q_scale, actual_k_scale, k, mode, **kwargs):
        assert actual_key is key and actual_k_scale is key_scale
        assert k == topk and mode == 1
        assert kwargs["return_value"] == 1 and kwargs["mask_mode"] == 0
        # Slots past the visible prefix deliberately contain finite stale IDs
        # that would survive an ID-bound-only check.
        n = query.shape[0]
        ids = torch.tensor([0, 1, 0, 0], dtype=torch.int32).expand(n, 1, k).clone()
        return ids, torch.ones_like(ids, dtype=torch.bfloat16)

    metadata, selection = Mock(return_value="official plan"), Mock(side_effect=select)
    monkeypatch.setattr(kimi_qli, "official_qli_ops", lambda: (metadata, selection))
    indices, scores = kimi_qli.select_local_prefix_candidates(
        query, key, weights, weights, key_scale, table, bounds, visible, quant_mode=1, topk=topk
    )

    assert [call.kwargs["batch_size"] for call in metadata.call_args_list] == [64, 3]
    first, second = [call.kwargs for call in selection.call_args_list]
    assert first["block_table"][:3].tolist() == [[2, 3], [0, 0], [3, 2]]
    assert first["seqused_k"][:3].tolist() == [2, 1, 5]
    assert second["block_table"].tolist() == [[0, 0], [0, 0], [0, 0]]
    assert second["cu_seqlens_q"].tolist() == [0, 1, 2, 3]
    assert indices[:, 0].tolist()[:3] == [[0, 1, -1, -1], [-1, -1, -1, -1], [0, 1, 0, 0]]
    assert (indices[64:] == -1).all()
    assert torch.equal(torch.isneginf(scores), indices == -1)


@pytest.mark.parametrize(
    "sharded,pcp,dsa_cp,turboquant,expected",
    [
        (True, 1, False, False, True),
        (False, 1, False, False, False),
        (True, 2, False, False, False),
        (True, 1, True, False, False),
        (True, 1, False, True, False),
    ],
)
def test_shared_index_coordinate_contract(sharded, pcp, dsa_cp, turboquant, expected):
    assert indexer.use_local_topk_output(sharded, pcp, dsa_cp, turboquant=turboquant) == expected
