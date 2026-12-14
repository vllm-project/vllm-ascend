# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.attention.gdn_output import grouped_spec_first, merge_mixed_gdn_output


@pytest.mark.parametrize(
    "mask,expected_order",
    [([True, True, False], True), ([False, True, True], False), ([True, False, True], None)],
)
def test_mixed_gdn_output_preserves_token_order(mask, expected_order, monkeypatch):
    mask = torch.tensor(mask)
    lengths = torch.tensor([2, 1, 3])
    spec_mask = mask.repeat_interleave(lengths)
    spec_ids = spec_mask.nonzero().flatten()
    prefill_ids = (~spec_mask).nonzero().flatten()
    order = grouped_spec_first(mask, int(mask.sum()))
    assert order is expected_order

    # Noncontiguous head-major output and a graph-padding row after the active rows.
    rows = torch.arange(6 * 3 * 2, dtype=torch.bfloat16).reshape(6, 3, 2)
    spec = rows[spec_ids].unsqueeze(0)
    prefill = rows[prefill_ids].transpose(0, 1).contiguous().transpose(0, 1).unsqueeze(0)
    padded = torch.full((7, 3, 2), -1, dtype=rows.dtype)
    if order is not None:

        def unexpected_scatter(*args, **kwargs):
            pytest.fail("Contiguous request groups should copy directly into the output")

        monkeypatch.setattr(torch.Tensor, "index_copy_", unexpected_scatter)
    merge_mixed_gdn_output(padded[:6], spec, prefill, spec_ids, prefill_ids, order)
    assert torch.equal(padded[:6], rows)
    assert (padded[6] == -1).all()


def test_mixed_gdn_output_snapshots_aliased_sources():
    out = torch.arange(8).reshape(4, 2)
    expected = torch.cat((out[2:], out[:2]))
    merge_mixed_gdn_output(
        out, out[2:].unsqueeze(0), out[:2].unsqueeze(0), torch.tensor([0, 1]), torch.tensor([2, 3]), True
    )
    assert torch.equal(out, expected)
