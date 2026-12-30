# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_triton import tree_recurrent

HEADS, NV, DK, DV = 2, 4, 4, 8
SLOTS = 12


def _dyadic(shape, rng, scale=2):
    """Small dyadic rationals keep every FP32 product and sum exact."""
    return (torch.randint(-scale, scale + 1, shape, generator=rng).float() / scale).bfloat16()


def _tree_inputs(rng, decay):
    """Two packed requests: 0 -> 1 -> {2, 3} with a branch, and a chain.

    Request 0 writes pages 4..7 and names page 8 as its root column; request 1
    writes pages 9..10 and names page 11. Node 3 reloads node 1's stored page
    while node 2 continues node 1's in-register state.
    """
    tokens = 6
    q = _dyadic((tokens, HEADS, DK), rng)
    k = _dyadic((tokens, HEADS, DK), rng)
    v = _dyadic((tokens, NV, DV), rng)
    beta = _dyadic((tokens, NV), rng)
    g = torch.randn(tokens, NV, generator=rng) if decay else torch.zeros(tokens, NV)
    offsets = torch.tensor([0, 4, 6], dtype=torch.int32)
    pages = torch.full((2, SLOTS), -1, dtype=torch.int32)
    pages[0, :4] = torch.tensor([4, 5, 6, 7], dtype=torch.int32)
    pages[0, 8] = 8
    pages[1, :2] = torch.tensor([9, 10], dtype=torch.int32)
    pages[1, 11] = 11
    columns = torch.full((2, SLOTS), -1, dtype=torch.int32)
    columns[0, :4] = torch.tensor([8, 0, 1, 1], dtype=torch.int32)
    columns[1, :2] = torch.tensor([11, 0], dtype=torch.int32)
    state = torch.zeros((SLOTS, NV, DV, DK), dtype=torch.bfloat16)
    state[8] = _dyadic((NV, DV, DK), rng)
    state[11] = _dyadic((NV, DV, DK), rng)
    return q, k, v, g, beta, state, offsets, pages, columns


def _reference(q, k, v, g, beta, state, offsets, pages, columns):
    """FP32 walk mirroring the kernel: reload on branch changes, round stores."""
    gqa = NV // HEADS
    scale = DK**-0.5
    qf, kf, vf, gf, bf = q.float(), k.float(), v.float(), g.float(), beta.float()
    pages_np, columns_np = pages.tolist(), columns.tolist()
    offs = offsets.tolist()
    stored = {page: state[page].float().clone() for page in range(state.shape[0])}
    out = torch.empty_like(v)
    for row in range(len(offs) - 1):
        start, end = offs[row], offs[row + 1]
        current = stored[pages_np[row][columns_np[row][0]]].clone()
        prev_write = -1
        for token in range(start, end):
            node = token - start
            parent_page = pages_np[row][columns_np[row][node]]
            if node > 0 and parent_page != prev_write:
                current = stored[parent_page].clone()
            for head in range(NV):
                s = current[head]
                s = s * torch.exp(gf[token, head])
                k_vec = kf[token, head // gqa]
                k_sum = (s * k_vec).sum(-1)
                delta = (vf[token, head] - k_sum) * bf[token, head]
                s = s + delta[:, None] * k_vec[None, :]
                out[token, head] = (s * (qf[token, head // gqa] * scale)).sum(-1)
                current[head] = s
            stored[pages_np[row][node]] = current.to(state.dtype).float()
            prev_write = pages_np[row][node]
    return out


@pytest.mark.parametrize("decay", [False, True], ids=["identity-decay", "random-decay"])
def test_tree_recurrent_matches_reference(decay):
    rng = torch.Generator().manual_seed(29328)
    q, k, v, g, beta, state, offsets, pages, columns = _tree_inputs(rng, decay)
    expected = _reference(q, k, v, g, beta, state.clone(), offsets, pages, columns)
    out = tree_recurrent(
        q.npu(),
        k.npu(),
        v.npu(),
        g.npu(),
        beta.npu(),
        state.npu(),
        offsets.npu(),
        pages.npu(),
        columns.npu(),
    )
    if decay:
        # Random decay compares within the BF16 output resolution.
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-2, atol=1e-3)
    else:
        # Identity decay keeps every product dyadic and exact.
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
