# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.pull_request.ops.singlecard_ops.triton.tree_test_utils import (
    empty_tree,
    reference_tree,
)
from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_dflash2_tree


@pytest.mark.parametrize(
    ("batch", "budget", "candidates"),
    [
        (2, 7, 64),
        (2, 33, 64),
        (1, 3, 16),
        (2, 7, 16),
        (1, 15, 16),
        (2, 15, 16),
        (3, 15, 16),
        (8, 15, 16),
        (4, 31, 16),
        (8, 63, 16),
    ],
)
def test_dflash2_transition_scores_and_expansion(batch, budget, candidates):
    depth, rank, vocab = min(budget, 15) if candidates == 16 else 15, 256, 256
    rng = torch.Generator().manual_seed(23324)
    ids = torch.stack([torch.randperm(vocab, generator=rng)[:candidates] for _ in range(batch * depth)])
    ids = ids.int().view(batch, depth, candidates)
    roots = torch.tensor([5, 143, 11, 197, 148, 0, 255, 72], dtype=torch.int32)[:batch]
    unary = torch.randn(batch, depth, candidates, generator=rng) * 2.0

    # Small dyadic factors make the dot products exact before BF16 rounding.
    def factors(*shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 4).bfloat16()

    pred = factors(vocab, rank)
    succ = factors(vocab, rank)
    hidden = factors(batch, depth, rank)
    output_tokens, output_parents = empty_tree(batch, budget)
    build_dflash2_tree(
        ids.npu(),
        unary.npu(),
        hidden.npu(),
        roots.npu(),
        pred.npu(),
        succ.npu(),
        output_tokens,
        output_parents,
    )
    tokens = output_tokens.cpu().tolist()
    parents = output_parents.cpu().tolist()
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
        expected_tokens, expected_parents = reference_tree(
            ids[row].tolist(), values.tolist(), slots.tolist(), budget, candidates
        )
        assert tokens[row] == expected_tokens
        assert parents[row] == expected_parents
