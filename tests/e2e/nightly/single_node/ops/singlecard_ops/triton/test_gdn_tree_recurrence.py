# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_topology import build_gdn_tree_state_and_conv_indices


def _reference_recurrence(query, key, value, gate, beta, initial, parents, scale):
    states, outputs = [], []
    for node, parent in enumerate(parents):
        state = initial if parent is None else states[parent]
        state = state * gate[node].exp()[:, None, None]
        # This fixture has one query/key head shared by all value heads.
        q, k = query[node, 0].float(), key[node, 0].float()
        delta = (value[node].float() - state @ k) * beta[node, :, None].float()
        state = state + delta.unsqueeze(-1) * k
        states.append(state)
        outputs.append(state @ (q * scale))
    return torch.stack(outputs).to(torch.bfloat16), torch.stack(states)


@pytest.mark.parametrize("budget", [1, 3, 16, 32, 128])
def test_gdn_verification_reads_each_nodes_parent_page(budget):
    slots, value_heads, head_dim = budget + 1, 2, 128
    parents = [None, 0, 0, 1] + [2] * max(0, budget - 3)
    parents = parents[:slots]
    depths = ([1, 1] + [2] * budget)[:budget]
    counts = torch.tensor([budget], dtype=torch.int32, device="npu")
    init_columns, _, _ = build_gdn_tree_state_and_conv_indices(
        torch.tensor([parents[1:]], device="npu"),
        counts,
        torch.tensor([depths], device="npu"),
        torch.ones_like(counts),
        torch.zeros((1, 16), dtype=torch.int32, device="npu"),
        torch.zeros_like(counts),
        width=4,
    )

    query = torch.zeros((slots, 1, head_dim), dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    query[:, :, :2] = 1
    key[:, :, 0] = 1
    values = torch.arange(slots * value_heads * head_dim).reshape(slots, value_heads, head_dim)
    value = ((values // (2 * head_dim) + values % 11) % 17 - 8).to(torch.bfloat16)
    beta = torch.full((slots, value_heads), 0.5, dtype=torch.bfloat16)
    gate = torch.zeros((slots, value_heads), dtype=torch.float32)
    scale = 0.5
    initial = torch.full((value_heads, head_dim, head_dim), 0.25)
    expected_out, expected_states = _reference_recurrence(query, key, value, gate, beta, initial, parents, scale)

    # Use disjoint, reversed write pages. Root reads the historical value in
    # its own page, an ordinary child reads the page written by its parent.
    pages = torch.arange(slots, 0, -1, dtype=torch.int32, device="npu")
    state = torch.full((slots + 1, value_heads, head_dim, head_dim), -1.0, device="npu")
    state[slots].copy_(initial)
    out = npu_recurrent_gated_delta_rule_tree_triton(
        query.npu(),
        key.npu(),
        value.npu(),
        state,
        beta=beta.npu(),
        g=gate.npu(),
        scale=scale,
        actual_seq_lengths=torch.tensor([0, slots], dtype=torch.int32, device="npu"),
        ssm_state_indices=pages,
        init_state_indices=pages.gather(0, init_columns.flatten()),
    )

    # One-hot keys and dyadic operands make these fixture results exact.
    torch.testing.assert_close(out.cpu(), expected_out, rtol=0, atol=0)
    actual_states = state.cpu()
    torch.testing.assert_close(actual_states[1:].flip(0), expected_states, rtol=0, atol=0)
    torch.testing.assert_close(actual_states[0], torch.full_like(initial, -1), rtol=0, atol=0)
