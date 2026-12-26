# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card Triton tests for DSV4.1 A5 ``stage_tree_batch`` input preparation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens, expand_idx_mapping, prepare_pos_seq_lens

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import empty_layout, i32
from vllm_ascend.ops.triton.spec_decode.tree.a5_packed_pages import (
    allocate_a5_scratch_plane,
    build_a5_scratch_write_slots,
)
from vllm_ascend.worker.v2.spec_decode.tree.chain_pack import stage_tree_batch
from vllm_ascend.worker.v2.spec_decode.tree.shape import TreeShape


def _make_pool(parents_rows, depths_rows, num_nodes_rows, budget):
    rows = len(parents_rows)
    pool = empty_layout(rows, budget)
    pool.parents.copy_(torch.tensor(parents_rows, dtype=torch.int32))
    pool.depths.copy_(torch.tensor(depths_rows, dtype=torch.int32))
    pool.num_nodes.copy_(torch.tensor(num_nodes_rows, dtype=torch.int32))
    return pool


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("drafts", [0, 2, 3])
def test_linear_slot_mapping_before_stage_tree_batch(prefill, drafts):
    """Reorder request slots, truncate a proposal and keep prompt/padding untouched."""
    mapping = torch.tensor([1, 2, 0], dtype=torch.int64, device="npu")
    prompt = [51, 52, 53] if prefill else [8]
    start = len(prompt)
    end = start + drafts + 1
    qsl_list = [0, start, end, end + 1]
    cu_list = [0, 1, drafts + 2, drafts + 3]
    qsl = i32(qsl_list)
    cu = i32(cu_list)
    # Deliberately poison slots 0 and 1 with stale topology; only slot 2 carries drafts.
    pool = _make_pool(
        [[0, 1, 1], [0, 0, 0], [0, 0, 1]],
        [[1, 2, 3], [5, 6, 7], [1, 1, 2]],
        [3, 3, 3],
        budget=3,
    )
    pos = torch.full((end + 2,), -1, dtype=torch.int64, device="npu")
    pos_ptr = pos.data_ptr()
    lengths = i32([-1] * 5)
    ids = i32(prompt + [-1] * (drafts + 3))
    prepare_pos_seq_lens(mapping, qsl, i32([2, 5, 10]), pos, lengths)
    expanded, local = expand_idx_mapping(mapping, drafts + 3, cu, 4)
    logits = combine_sampled_and_draft_tokens(
        ids,
        mapping,
        i32([7, 8, 9]),
        qsl,
        lengths,
        i32([1, 8 if prefill else 3, 8]),
        i32([[10, 11, 12], [20, 21, 22], [30, 31, 32]]),
        cu,
        drafts + 3,
    )
    # A single physical block per request makes the linear slot mapping explicit.
    slots = 128 + pos[start:end]
    batch = SimpleNamespace(
        num_reqs=3,
        num_tokens=end + 1,
        num_draft_tokens=drafts,
        num_draft_tokens_per_req=[0, drafts, 0],
        query_start_loc_np=qsl_list,
        query_start_loc=qsl,
        cu_num_logits=cu,
        idx_mapping=mapping,
        positions=pos,
        is_prefilling_np=[prefill, False, False],
        prefill_len_np=[5 + start, 10, 2],
        num_computed_prefill_tokens_np=[5, 10, 2],
    )
    shape = TreeShape(depth=3, budget=3, topk=2)
    stage_tree_batch(batch, pool, shape)

    assert pos.data_ptr() == pos_ptr
    assert slots.cpu().tolist() == list(range(138, 139 + drafts))
    assert ids.cpu().tolist() == prompt + [9, 30, 31, 32][: drafts + 1] + [7, -1]
    assert expanded.cpu().tolist() == [1] + [2] * (drafts + 1) + [0]
    assert local.cpu().tolist() == [0, *range(drafts + 1), 0]
    assert logits.cpu().tolist() == list(range(start - 1, end + 1))
    assert lengths.cpu().tolist() == [5 + start, 11 + drafts, 3, 0, 0]

    expected_pos = list(range(5, 5 + start)) + [10, 11, 11, 12][: drafts + 1] + [2, -1]
    assert pos.cpu().tolist() == expected_pos

    if drafts == 0:
        assert not hasattr(batch, "tree_plan")
        assert not hasattr(batch, "tree_layout")
        return

    assert batch.tree_layout.num_nodes.cpu().tolist() == [0, drafts, 0]
    assert batch.tree_layout.parents[1, :drafts].cpu().tolist() == [0, 0, 1][:drafts]
    assert batch.tree_plan["counts"].cpu().tolist() == [0, drafts, 0]
    assert batch.tree_plan["tree_rows"][:start].cpu().tolist() == [False] * start
    assert batch.tree_plan["tree_rows"][end].item() is False
    assert batch.tree_plan["req_valid"][:start].cpu().tolist() == [False] * start
    assert batch.tree_plan["req_valid"][end].item() is False
    assert batch.tree_plan["depths"][start:end].cpu().tolist() == [0, 1, 1, 2][:drafts + 1]

    # Siblings share the same RoPE position but receive distinct physical scratch slots.
    if drafts >= 2:
        assert pos[start + 1].item() == pos[start + 2].item() == 11
        # 3 requests with min stride 16 require 3 scratch pages above scratch_base=2.
        cache = torch.zeros((6, 16, 4), dtype=torch.float32, device="npu")
        alloc = allocate_a5_scratch_plane(batch.tree_plan, cache, storage_block_size=16, scratch_base=2)
        flat_slots, coords = build_a5_scratch_write_slots(batch.tree_plan, alloc, ratio=1)
        assert flat_slots[start + 1].item() >= 0
        assert flat_slots[start + 2].item() >= 0
        assert flat_slots[start + 1].item() != flat_slots[start + 2].item()
        assert coords[start + 1].cpu().tolist() != coords[start + 2].cpu().tolist()


def test_short_proposal_and_dummy_do_not_reuse_stale_parents():
    pool = _make_pool([[0, 0, 2, 3]], [[1, 1, 3, 4]], [2], budget=4)
    shape = TreeShape(depth=4, budget=4, topk=2)
    pos = torch.arange(20, 25, dtype=torch.int64, device="npu")
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=5,
        num_draft_tokens=0,
        num_draft_tokens_per_req=[0],
        query_start_loc_np=[0, 5],
        query_start_loc=i32([0, 5]),
        cu_num_logits=i32([0, 5]),
        idx_mapping=torch.tensor([0], dtype=torch.int64, device="npu"),
        positions=pos,
    )
    # Dummy/zero-draft step must leave batch positions and topology untouched.
    stage_tree_batch(batch, pool, shape)
    assert not hasattr(batch, "tree_layout")
    assert pos.cpu().tolist() == [20, 21, 22, 23, 24]

    batch.num_draft_tokens = 4
    batch.num_draft_tokens_per_req = [4]
    stage_tree_batch(batch, pool, shape)
    assert batch.tree_layout.num_nodes.cpu().tolist() == [2]
    assert batch.tree_plan["depths"].cpu().tolist() == [0, 1, 1, 0, 0]
    assert batch.tree_plan["token_valid"].cpu().tolist() == [True, True, True, False, False]
    assert batch.tree_plan["req_valid"].cpu().tolist() == [True, True, True, False, False]
    # Root and valid siblings get [20, 21, 21]; truncated tail falls back to root pos 20.
    assert pos.cpu().tolist() == [20, 21, 21, 20, 20]


def test_prefill_placeholder_drafts_do_not_consume_stale_topology():
    # Request 0 is a prefill tail with 2 real prompt tokens and 2 placeholder drafts.
    pool = _make_pool([[0, 0, 1], [0, 0, 1]], [[1, 1, 2], [1, 1, 2]], [3, 3], budget=3)
    shape = TreeShape(depth=3, budget=3, topk=2)
    pos = torch.tensor([10, 11, 12, 13, 30, 31, 32, 33], dtype=torch.int64, device="npu")
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=8,
        num_draft_tokens=3,
        num_draft_tokens_per_req=[2, 3],
        query_start_loc_np=[0, 4, 8],
        query_start_loc=i32([0, 4, 8]),
        cu_num_logits=i32([0, 1, 5]),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64, device="npu"),
        positions=pos,
        is_prefilling_np=[True, False],
        prefill_len_np=[12, 30],
        num_computed_prefill_tokens_np=[10, 30],
    )
    stage_tree_batch(batch, pool, shape)
    assert batch.tree_plan["mixed"] is True
    assert batch.tree_plan["linear_lengths"].cpu().tolist() == [2, 0]
    assert batch.tree_plan["counts"].cpu().tolist() == [0, 3]
    assert batch.tree_plan["token_valid"].cpu().tolist() == [True, True, False, False, True, True, True, True]
    assert batch.tree_plan["req_valid"].cpu().tolist() == [False, False, False, False, True, True, True, True]
    assert pos.cpu().tolist() == [10, 11, 12, 13, 30, 31, 31, 32]


def test_cu_num_logits_clamps_verified_nodes_and_preserves_distinct_scratch():
    pool = _make_pool([[0, 0, 1, 2]], [[1, 1, 2, 3]], [4], budget=4)
    shape = TreeShape(depth=4, budget=4, topk=2)
    pos = torch.arange(50, 55, dtype=torch.int64, device="npu")
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=5,
        num_draft_tokens=4,
        num_draft_tokens_per_req=[4],
        query_start_loc_np=[0, 5],
        query_start_loc=i32([0, 5]),
        # Only root + 2 draft logits available -> clamp count from 4 to 2.
        cu_num_logits=i32([0, 3]),
        idx_mapping=torch.tensor([0], dtype=torch.int64, device="npu"),
        positions=pos,
    )
    stage_tree_batch(batch, pool, shape)
    assert batch.tree_layout.num_nodes.cpu().tolist() == [2]
    assert batch.tree_plan["token_valid"].cpu().tolist() == [True, True, True, False, False]
    assert pos.cpu().tolist() == [50, 51, 51, 50, 50]

    cache = torch.zeros((4, 16, 4), dtype=torch.float32, device="npu")
    alloc = allocate_a5_scratch_plane(batch.tree_plan, cache, storage_block_size=16, scratch_base=2)
    flat_slots, _ = build_a5_scratch_write_slots(batch.tree_plan, alloc, ratio=1)
    assert flat_slots[1].item() >= 0
    assert flat_slots[2].item() >= 0
    assert flat_slots[1].item() != flat_slots[2].item()
    assert flat_slots[3].item() == -1
    assert flat_slots[4].item() == -1
