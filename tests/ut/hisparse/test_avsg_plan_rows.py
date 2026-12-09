# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.hisparse.avsg.lifecycle import update_plan_rows


@pytest.mark.skipif(not torch_npu.npu.is_available(), reason="requires an Ascend NPU")
def test_plan_rows_invalidate_only_affected_requests():
    def integers(*values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    # Use strided rows, including a partial tile beyond the first 1024 columns.
    cols = 1025
    source = torch.arange(4 * cols * 2, device="npu", dtype=torch.int32).view(4, -1)[:, ::2]
    prior = 128 * cols - 1
    group = SimpleNamespace(
        previous=integers(prior - 128, prior, prior, prior), previous_source=source.clone(),
        state=integers(0, 1, 2, 3), epochs=integers(1, 1, 1, 1), last_epoch=integers(1).squeeze(0),
        status=torch.zeros((4, 16384), dtype=torch.int32, device="npu"), page_size=128,
    )
    # Row 0 appends a new page, row 1 rolls back, row 2 changes its owner,
    # and row 3 replaces the final page that was already visible to Match.
    source[0, -1] += 1
    source[3, -1] += 1
    first = integers(prior, prior - 1, prior, prior)
    epochs = integers(1, 1, 2, 1)
    state = integers(0, 1, 3, 3)
    update_plan_rows(group, source, state, epochs, group.last_epoch.clone(), first)
    assert (group.status[0] == 0).all().item()
    assert (group.status[1:] == -1).all().item()
    for actual, expected in ((group.previous, first + 1), (group.previous_source, source),
                             (group.state, state), (group.epochs, epochs)):
        assert torch.equal(actual, expected)

    # A capture epoch change invalidates every row before the new epoch is published.
    group.status.zero_()
    capture = group.last_epoch + 1
    update_plan_rows(group, source, state, epochs, capture, first + 1)
    assert (group.status == -1).all().item()
    assert torch.equal(group.last_epoch, capture)
