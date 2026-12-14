# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.hisparse.avsg import runner
from vllm_ascend.hisparse.avsg.kv import AVSGPlanGroup
from vllm_ascend.hisparse.avsg.runner import prepare_query_inputs


def plan_group(columns):
    table = torch.ones(4, columns, dtype=torch.int32)
    return AVSGPlanGroup(
        SimpleNamespace(hot_block_table=table, source_block_table=table, max_num_reqs=4, hot=torch.empty(1, 128, 1))
    )


@pytest.mark.parametrize("strided", [False, True])
def test_plan_consumes_private_topk_and_masks_padding(strided):
    indexer = torch.arange(32, dtype=torch.int32).view(16, 1, 2)
    original = indexer.clone()
    private = torch.where(indexer >= 0, indexer, -1)
    if strided:
        private = private.transpose(0, 2).contiguous().transpose(0, 2)
    group = plan_group(1)
    ends = torch.tensor([4, 8, 12, 12], dtype=torch.int32)
    lengths = torch.full_like(ends, 128)

    def match(table, status, selected, source, seq, query, **attrs):
        assert attrs == {"selection_topk_block_size": 1, "kv_block_size": 128}
        assert selected.is_contiguous() and seq.tolist() == [128, 128, 128, 0]
        if not strided:
            assert selected.data_ptr() == private.data_ptr()
        selected.fill_(7)
        selected[:, :, 0] = -1
        return None, None, selected.new_ones(16, 1)

    with patch.object(torch.ops.custom, "npu_avsg_match", match, create=True):
        state = torch.tensor([2, 0, 1, -1])
        meta = SimpleNamespace(req_id_per_token=torch.arange(4).repeat_interleave(4), num_actual_tokens=12)
        cache = {}
        inputs = prepare_query_inputs(cache, meta, ends, lengths, state, private.size(0))
        assert prepare_query_inputs(cache, meta, ends, lengths, state, private.size(0)) is inputs
        length, _, query_ends, _, _, padded, _ = inputs
        assert padded.tolist() == [False] * 12 + [True] * 4
        selected, _, count = group.plan(private, group.table, length, query_ends, padded)
    assert torch.equal(indexer, original)
    assert selected[:12, 0].tolist() == [[7, -1]] * 12
    assert selected[12:].eq(-1).all()
    assert count[:12].eq(1).all() and count[12:].eq(0).all()


def test_decode_passes_per_request_hot_lengths_to_attention():
    group = plan_group(64)
    handle = SimpleNamespace(
        group=group,
        marker=None,
        empty_src=None,
        empty_dst=None,
        hot=None,
        source=torch.empty(0),
        is_group_leader=True,
        source_block_table=group.table,
        request_state_indices=torch.tensor([0, 1, -1, 3]),
        runtime=SimpleNamespace(row_epochs=torch.zeros(4)),
    )

    def read_lengths(q, rope, hot, indices, meta, ends, plan):
        return plan.hot_lengths[: ends.numel()].tolist()

    impl = SimpleNamespace(avsg_layer=handle, _attention_hot_pages=read_lengths)
    meta = SimpleNamespace(
        num_prefills=0, num_actual_tokens=12, req_id_per_token=torch.tensor([0, 1, 3]).repeat_interleave(4)
    )
    ends = torch.tensor([4, 8, 8, 12], dtype=torch.int32)
    lengths = torch.tensor([1224, 33, 0, 9550], dtype=torch.int32)
    q = torch.empty(16, 1)
    topk = torch.zeros(12, 1, 2, dtype=torch.int32)

    def match(table, status, slots, *args, **kwargs):
        slots.fill_(-1)
        slots[2, 0, 1] = last_slot
        return None, None, slots.new_zeros(12, 1)

    with (
        patch.object(torch.ops.custom, "npu_avsg_match", match, create=True),
        patch.object(torch.ops.custom, "npu_avsg_copy", create=True),
        patch.object(runner, "update_plan_rows"),
    ):
        for last_slot, first_length in [(1500, 1501), (1223, 1224), (8191, 8192)]:
            observed = runner.run(impl, q, None, topk, meta, ends, lengths)
            assert observed == [first_length, 33, 8192, 8192]
