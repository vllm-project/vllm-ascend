# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.hisparse.avsg.kv import AVSGPlanGroup


@pytest.mark.parametrize("strided", [False, True])
def test_plan_consumes_private_topk_and_masks_padding(strided):
    indexer = torch.arange(32, dtype=torch.int32).view(16, 1, 2)
    original = indexer.clone()
    private = torch.where(indexer >= 0, indexer, -1)
    if strided:
        private = private.transpose(0, 2).contiguous().transpose(0, 2)
    group = AVSGPlanGroup(torch.ones(4, 1, dtype=torch.int32), 128, 536)
    ends = torch.tensor([4, 8, 12, 12], dtype=torch.int32)
    lengths = torch.full_like(ends, 128)

    def match(table, status, selected, source, seq, query, **attrs):
        assert attrs["hot_page_stride"] == 536
        assert selected.is_contiguous() and seq.tolist() == [128, 128, 128, 0]
        if not strided:
            assert selected.data_ptr() == private.data_ptr()
        selected.fill_(7)
        return None, None, selected.new_ones(16, 1)

    with patch.object(torch.ops.custom, "npu_avsg_match", match, create=True):
        active = torch.tensor([True, True, True, False])
        selected, _, count = group.plan(private, group.table, lengths, ends, active)
    assert torch.equal(indexer, original)
    assert selected[:12].eq(7).all() and selected[12:].eq(-1).all()
    assert count[:12].eq(1).all() and count[12:].eq(0).all()
