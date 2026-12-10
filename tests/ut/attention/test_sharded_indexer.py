# SPDX-License-Identifier: Apache-2.0
"""DCP candidate collective boundaries and shared-index coordinate contracts."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.context_parallel import sharded_indexer as indexer


@pytest.mark.parametrize("rows,expected_tiles", [(0, []), (1, [1]), (256, [256]), (257, [256, 1])])
@pytest.mark.parametrize("return_local", [False, True])
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize("presorted", [False, True])
def test_distributed_topk_collective_boundaries(
    monkeypatch, rows, expected_tiles, return_local, with_lengths, presorted
):
    ops: Any = ModuleType("vllm_ascend.ops.triton.sharded_indexer")
    ops.pack_local_candidates = Mock(side_effect=lambda ids, scores, *args, **kwargs: ids)
    ops.use_sorted_candidate_pack = Mock(return_value=presorted)

    def merge(packed, count, world, topk, *, out, **kwargs):
        out.copy_(packed[:count])

    ops.merge_packed_candidates = Mock(side_effect=merge)
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    monkeypatch.setattr(indexer, "MAX_GATHERED_CANDIDATE_BYTES", 1)
    ids = torch.arange(rows * 7, dtype=torch.int32).reshape(rows, 1, 7)
    gather = Mock(side_effect=lambda packed, dim: torch.cat((packed, packed), dim))
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=gather)
    lengths = torch.arange(rows, dtype=torch.int32) if with_lengths else None
    actual = indexer.distributed_topk(
        ids, ids.float(), group, 7, 128, return_local=return_local, visible_lengths=lengths
    )
    assert torch.equal(actual, ids)
    assert [call.args[0].shape[0] for call in gather.call_args_list] == expected_tiles
    assert ops.merge_packed_candidates.call_count == len(expected_tiles)
    start = 0
    for call, count in zip(ops.pack_local_candidates.call_args_list, expected_tiles):
        assert call.kwargs["sort_candidates"] == presorted
        assert call.kwargs["fuse_sort"] == return_local
        if lengths is None:
            assert call.kwargs["visible_lengths"] is None
        else:
            torch.testing.assert_close(call.kwargs["visible_lengths"], lengths[start : start + count])
        start += count
    for call in ops.merge_packed_candidates.call_args_list:
        assert call.kwargs["local_rank"] == (1 if return_local else None)
        assert call.kwargs["presorted"] == presorted
        assert call.kwargs["owner_sharded"] == return_local


@pytest.mark.parametrize("world,expected", [(8, 2048), (16, 1024)])
def test_candidate_memory_budget(world, expected):
    assert indexer.gathered_candidate_row_tile(4096, world, 2048) == expected


@pytest.mark.parametrize("local_k,topk", [(0, 7), (7, 0)])
def test_empty_candidate_or_output_width(monkeypatch, local_k, topk):
    ops: Any = ModuleType("vllm_ascend.ops.triton.sharded_indexer")
    ops.pack_local_candidates = Mock()
    ops.merge_packed_candidates = Mock()
    ops.use_sorted_candidate_pack = Mock()
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    ids = torch.empty((3, 1, local_k), dtype=torch.int32)
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=Mock())
    result = indexer.distributed_topk(ids, ids.float(), group, topk, 1, return_local=True)
    assert result.shape == (3, 1, topk)
    assert (result == -1).all()
    group.all_gather.assert_not_called()


@pytest.mark.parametrize(
    "sharded,dsa_cp,turboquant,expected",
    [
        (True, False, False, True),
        (False, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
    ],
)
def test_shared_index_coordinate_contract(sharded, dsa_cp, turboquant, expected):
    assert indexer.use_local_topk_output(sharded, dsa_cp, turboquant=turboquant) == expected
