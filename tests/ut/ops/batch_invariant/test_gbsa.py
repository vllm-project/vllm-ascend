# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.ops.batch_invariant import gbsa


@pytest.mark.parametrize("rows", [1, 31, 32, 33, 65])
def test_batch_invariant_gbsa_keeps_logical_rows_across_tiles(rows):
    def attention(q, k, v, ids, pages, req, pos, lengths, dest):
        assert len(q) == len(ids) == len(req) == len(pos)
        assert len(q) % 32 == 0
        assert torch.equal(ids[:, 0], pos)
        assert torch.equal(req, pos % 2)
        dest[:, 0, 0] = q[:, 0, 0] + pages[req, 0] + lengths[req]

    pos = torch.arange(rows)
    q = pos.float().reshape(-1, 1, 1)
    cache = torch.empty(0)
    table = torch.tensor([[7], [2]])
    lengths = torch.tensor([101, 103])
    out = torch.empty_like(q)
    gbsa.batch_invariant_gbsa(attention, q, cache, cache, pos[:, None], table, pos % 2, pos, lengths, out)
    assert torch.equal(out.flatten(), pos + torch.where(pos % 2 == 0, 108, 105))
