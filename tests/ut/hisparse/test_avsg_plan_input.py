# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.hisparse.avsg.runner import prepare_query_inputs
from vllm_ascend.hisparse.avsg.kv import AVSGPlanGroup


@pytest.mark.parametrize("strided", [False, True])
def test_plan_consumes_private_topk_and_masks_padding(strided):
    indexer = torch.arange(32, dtype=torch.int32).view(16, 1, 2)
    original = indexer.clone()
    private = torch.where(indexer >= 0, indexer, -1)
    if strided:
        private = private.transpose(0, 2).contiguous().transpose(0, 2)
    group = AVSGPlanGroup(torch.ones(4, 1, dtype=torch.int32), 128)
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
