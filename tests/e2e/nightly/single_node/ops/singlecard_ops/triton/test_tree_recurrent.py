# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_triton import tree_recurrent


def _dyadic(shape, rng, scale=2):
    """Small dyadic rationals keep every FP32 product and sum exact."""
    return (torch.randint(-scale, scale + 1, shape, generator=rng).float() / scale).bfloat16()


def _tree_inputs(rng, decay, heads, nv, dk, dv, row_tokens, slots):
    """Packed requests: 0 -> 1 -> {2, 3} with a branch, then a chain.

    Each request owns its pages and names its root column; node 3 reloads
    node 1's stored page while node 2 continues node 1's in-register state.
    A zero-length row owns a root page but writes nothing.
    """
    tokens = sum(row_tokens)
    q = _dyadic((tokens, heads, dk), rng)
    k = _dyadic((tokens, heads, dk), rng)
    v = _dyadic((tokens, nv, dv), rng)
    beta = _dyadic((tokens, nv), rng)
    g = torch.randn(tokens, nv, generator=rng) if decay else torch.zeros(tokens, nv)
    offsets = torch.tensor([0, *torch.tensor(row_tokens).cumsum(0).tolist()], dtype=torch.int32)
    rows = len(row_tokens)
    pages = torch.full((rows, slots), -1, dtype=torch.int32)
    columns = torch.full((rows, slots), -1, dtype=torch.int32)
    state = torch.zeros((rows * (slots + 1), nv, dv, dk), dtype=torch.bfloat16)
    nxt = 0
    for r, n in enumerate(row_tokens):
        root_page = nxt
        state[root_page] = _dyadic((nv, dv, dk), rng)
        nxt += 1
        columns[r, 0] = slots - 1
        pages[r, slots - 1] = root_page
        for t in range(n):
            pages[r, t] = nxt
            nxt += 1
            # Nodes 2+ descend from node 1, so node 3 branches off node 2 and
            # reloads node 1's page.
            columns[r, t] = slots - 1 if t == 0 else 0 if t == 1 else 1
    return q, k, v, g, beta, state, offsets, pages, columns


def _reference(q, k, v, g, beta, state, offsets, pages, columns):
    """FP32 walk mirroring the kernel: reload on branch changes, round stores.

    Returns the outputs and the final in-place state pages.
    """
    heads, dk = q.shape[-2:]
    nv, dv = v.shape[-2:]
    gqa = nv // heads
    scale = dk**-0.5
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
            for head in range(nv):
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
    final_state = torch.stack([stored[page] for page in range(state.shape[0])]).to(state.dtype)
    return out, final_state


# The 128-wide head dims on a single request select the BLOCK_V=32 tile on A5;
# the other shapes cover the multi-request branch reload and a padding row.
# Identity decay is bit-exact only where 1/sqrt(dk) is a dyadic rational
# (dk = 4 here); 1/sqrt(128) rounds in FP32, so that case always compares
# within the BF16 output resolution.
CASES = [
    pytest.param(2, 4, 4, 8, (4, 2), 12, True, id="two-requests"),
    pytest.param(2, 4, 128, 128, (4,), 8, False, id="dk-dv-128"),
    pytest.param(2, 4, 4, 8, (4, 0, 2), 12, True, id="empty-row"),
]


@pytest.mark.parametrize("decay", [False, True], ids=["identity-decay", "random-decay"])
@pytest.mark.parametrize(("heads", "nv", "dk", "dv", "row_tokens", "slots", "exact"), CASES)
def test_tree_recurrent_matches_reference(decay, heads, nv, dk, dv, row_tokens, slots, exact):
    rng = torch.Generator().manual_seed(29328)
    q, k, v, g, beta, state, offsets, pages, columns = _tree_inputs(
        rng, decay, heads, nv, dk, dv, row_tokens, slots
    )
    expected, expected_state = _reference(q, k, v, g, beta, state.clone(), offsets, pages, columns)
    device_state = state.npu()
    out = tree_recurrent(
        q.npu(),
        k.npu(),
        v.npu(),
        g.npu(),
        beta.npu(),
        device_state,
        offsets.npu(),
        pages.npu(),
        columns.npu(),
    )
    if decay or not exact:
        # Random decay (and the non-dyadic 1/sqrt(128) scaling) compares
        # within the BF16 output resolution.
        torch.testing.assert_close(out.cpu(), expected, rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(device_state.cpu(), expected_state, rtol=1e-2, atol=1e-3)
    else:
        # Identity decay keeps every product dyadic and exact, including the
        # in-place state pages the kernel writes.
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(device_state.cpu(), expected_state, rtol=0, atol=0)
