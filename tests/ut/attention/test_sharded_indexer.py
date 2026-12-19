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


@pytest.mark.parametrize(
    "presorted,owner_sharded,local_rank,world_size,is_a5,contig,expect_ascendc",
    [
        (True, True, 3, 16, False, True, True),
        (True, True, 0, 1, False, True, True),
        (True, True, 3, 16, True, True, False),
        (True, False, 3, 16, False, True, False),
        (False, True, 3, 16, False, True, False),
        (True, True, None, 16, False, True, False),
        (True, True, 0, 33, False, True, False),
        (True, True, 3, 16, False, False, False),
    ],
)
def test_merge_packed_candidates_ascendc_dispatch_and_guards(
    monkeypatch, presorted, owner_sharded, local_rank, world_size, is_a5, contig, expect_ascendc
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_ascend.ops.triton import sharded_indexer as sharded_ops

    power_of_two = lambda n: 1 << (n - 1).bit_length()
    monkeypatch.setattr(sharded_ops.triton, "next_power_of_2", power_of_two, raising=False)
    monkeypatch.setattr(sharded_ops, "is_950", lambda: is_a5)
    monkeypatch.setattr(sharded_ops, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(sharded_ops, "get_vectorcore_num", lambda: 48)

    fake_ascendc = Mock()
    fake_ns = Mock(sharded_indexer_merge_owner=fake_ascendc)
    monkeypatch.setattr(torch.ops, "_C_ascend", fake_ns, raising=False)

    triton_owner_launch = Mock()
    triton_owner_kernel = Mock()
    triton_owner_kernel.__getitem__ = Mock(return_value=triton_owner_launch)
    monkeypatch.setattr(sharded_ops, "_merge_owner_prefix", triton_owner_kernel)

    triton_merge_launch = Mock()
    triton_merge_kernel = Mock()
    triton_merge_kernel.__getitem__ = Mock(return_value=triton_merge_launch)
    monkeypatch.setattr(sharded_ops, "_merge_candidates", triton_merge_kernel)

    rows = 4
    topk = sharded_ops.MAX_FUSED_TOPK
    with FakeTensorMode():
        if contig:
            packed = torch.empty((world_size * rows, topk, 2), dtype=torch.int32, device="npu:0")
        else:
            packed = torch.empty_strided(
                (world_size * rows, topk, 2), (topk * 4, 4, 1), dtype=torch.int32, device="npu:0"
            )
        out = sharded_ops.merge_packed_candidates(
            packed,
            rows,
            world_size,
            topk,
            local_rank=local_rank,
            interleave=128,
            presorted=presorted,
            owner_sharded=owner_sharded,
        )
    assert out.shape == (rows, 1, topk)
    assert fake_ascendc.call_count == int(expect_ascendc)
    if expect_ascendc:
        assert fake_ascendc.call_args.args == (packed, out, rows, world_size, local_rank, 128, topk)
        assert triton_owner_launch.call_count == 0
        assert triton_merge_launch.call_count == 0
    else:
        assert triton_owner_launch.call_count + triton_merge_launch.call_count >= 1
