# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import i32
from vllm_ascend.attention.tree_attention.gdn_tree import _verify_gdn_tree_indexed
from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton
from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import build_gdn_tree_state_and_conv_indices
from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import compute_tree_verify_plan


def _gdn_verification_inputs(tokens, value_heads, head_dim):
    # One-hot keys and dyadic operands make the recurrence exact.
    query = torch.zeros((tokens, 1, head_dim), dtype=torch.bfloat16)
    key = torch.zeros_like(query)
    query[:, :, :2] = 1
    key[:, :, 0] = 1
    values = torch.arange(tokens * value_heads * head_dim).reshape(tokens, value_heads, head_dim)
    value = ((values // (value_heads * head_dim) + values % 11) % 17 - 8).to(torch.bfloat16)
    beta = torch.full((tokens, value_heads), 0.5, dtype=torch.bfloat16)
    gate = torch.zeros((tokens, value_heads), dtype=torch.float32)
    return query, key, value, gate, beta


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

    query, key, value, gate, beta = _gdn_verification_inputs(slots, value_heads, head_dim)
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
        ssm_state_indices=pages[None, :],
        init_state_columns=init_columns,
    )

    torch.testing.assert_close(out.cpu(), expected_out, rtol=0, atol=0)
    actual_states = state.cpu()
    torch.testing.assert_close(actual_states[1:].flip(0), expected_states, rtol=0, atol=0)
    torch.testing.assert_close(actual_states[0], torch.full_like(initial, -1), rtol=0, atol=0)

    # The next query only has a root. Its starting page can still be the
    # previous step's last column, well beyond the current query length.
    root_inputs = [x[:1] for x in (query, key, value, gate, beta)]
    next_out, next_states = _reference_recurrence(*root_inputs, expected_states[-1], [None], scale)
    init_columns[0, 0] = budget
    actual = npu_recurrent_gated_delta_rule_tree_triton(
        query[:1].npu(),
        key[:1].npu(),
        value[:1].npu(),
        state,
        beta=beta[:1].npu(),
        g=gate[:1].npu(),
        scale=scale,
        actual_seq_lengths=i32([0, 1]),
        ssm_state_indices=pages[None, :],
        init_state_columns=init_columns,
    )
    actual_states[slots] = next_states[0]
    torch.testing.assert_close(actual.cpu(), next_out, rtol=0, atol=0)
    torch.testing.assert_close(state.cpu(), actual_states, rtol=0, atol=0)


@pytest.mark.parametrize("budget", [16, 32])
def test_indexed_gdn_verification_with_ragged_rows_and_padding(budget):
    slots, value_heads, head_dim = budget + 1, 2, 128
    # The second root is token 3 in QKV and cell `slots` in the indexed plan.
    widths = [3, slots, 0]
    tokens = sum(widths)
    inputs = _gdn_verification_inputs(tokens, value_heads, head_dim)
    scale = 0.5
    pages = torch.full((len(widths), slots), -1, dtype=torch.int32)
    columns = torch.full_like(pages, -1)
    state = torch.full((tokens + 1, value_heads, head_dim, head_dim), -1.0)
    expected_state = state.clone()
    outputs = []
    start = 0
    for row, width in enumerate(widths[:-1]):
        end = start + width
        # Four children per parent keep the deepest path at four updates.
        # With integer roots, every scaled projection is exact in BF16.
        parents = [None] + [(node - 1) // 4 for node in range(1, width)]
        row_pages = torch.arange(end, start, -1)
        pages[row, :width] = row_pages
        columns[row, :width] = torch.tensor([2, *parents[1:]])
        initial = state[row_pages[2]].fill_(row + 1)
        out, states = _reference_recurrence(*(x[start:end] for x in inputs), initial, parents, scale)
        outputs.append(out)
        expected_state[row_pages] = states
        start = end

    pages = pages.npu()
    plan = compute_tree_verify_plan(i32(widths), slots, scratch_base=tokens)
    device_state = state.npu()
    actual = _verify_gdn_tree_indexed(
        *(x.unsqueeze(0).npu() for x in inputs),
        ssm_state=device_state,
        state_indices=pages,
        init_state_columns=columns.npu(),
        scale=scale,
        plan=plan,
        num_actual_tokens=tokens,
    )
    torch.testing.assert_close(actual.cpu(), torch.cat(outputs), rtol=0, atol=0)
    torch.testing.assert_close(device_state.cpu(), expected_state, rtol=0, atol=0)
