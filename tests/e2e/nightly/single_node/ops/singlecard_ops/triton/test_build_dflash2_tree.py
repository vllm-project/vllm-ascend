# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_test_utils import (
    assert_tree_row,
    empty_layout,
    reference_tree,
)
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_dflash2_tree


@pytest.mark.parametrize(("budget", "candidates"), [(7, 64), (33, 64), (15, 16)])
def test_dflash2_transition_scores_and_expansion(budget, candidates):
    batch, depth, rank, vocab = 2, 15, 256, 256
    rng = torch.Generator().manual_seed(23324)
    ids = torch.stack([torch.randperm(vocab, generator=rng)[:candidates] for _ in range(batch * depth)])
    ids = ids.int().view(batch, depth, candidates)
    roots = torch.tensor([5, 143], dtype=torch.int32)
    unary = torch.randn(batch, depth, candidates, generator=rng) * 2.0

    # Small dyadic factors make the dot products exact before BF16 rounding.
    def factors(*shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 4).bfloat16()

    pred = factors(vocab, rank)
    succ = factors(vocab, rank)
    hidden = factors(batch, depth, rank)
    layout = build_dflash2_tree(
        ids.npu(),
        unary.npu(),
        hidden.npu(),
        roots.npu(),
        pred.npu(),
        succ.npu(),
        empty_layout(batch, budget),
    )
    for row in range(batch):
        # Independently gather the root or previous level's candidates. Score
        # every edge on CPU, then expand the full sorted rows with a heap.
        parent_ids = torch.cat([roots[row].expand(1, candidates), ids[row, :-1]])
        left = pred[parent_ids.long()].float() * hidden[row, :, None, :].float()
        right = succ[ids[row].long()].float()
        correction = torch.einsum("dpr,dcr->dpc", left, right).bfloat16().float()
        logits = unary[row, :, None, :]
        scores = (logits + correction).log_softmax(-1)
        values, slots = scores.sort(descending=True)
        expected = reference_tree(ids[row].tolist(), values.tolist(), slots.tolist(), budget, candidates)
        assert_tree_row(layout, row, expected)
    assert layout.num_nodes.cpu().tolist() == [budget] * batch
