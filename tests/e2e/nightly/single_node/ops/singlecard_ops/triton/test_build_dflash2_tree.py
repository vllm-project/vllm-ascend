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


@pytest.mark.parametrize("budget", [7, 32, 33])
@pytest.mark.parametrize("unary_dtype", [torch.float32, torch.bfloat16], ids=["fp32-unary", "bf16-unary"])
def test_dflash2_transition_scores_and_expansion(budget, unary_dtype):
    batch, depth, candidates, rank, vocab = 2, 15, 64, 256, 256
    rng = torch.Generator().manual_seed(23324)
    ids = torch.stack([torch.randperm(vocab, generator=rng)[:candidates] for _ in range(batch * depth)])
    # The production path feeds int64 candidate and root IDs.
    ids = ids.view(batch, depth, candidates)
    roots = torch.tensor([5, 143], dtype=torch.int64)
    unary = (torch.randn(batch, depth, candidates, generator=rng) * 2.0).to(unary_dtype)

    # Small dyadic factors make the dot products exact before BF16 rounding.
    def factors(*shape):
        return (torch.randint(-2, 3, shape, generator=rng) / 4).bfloat16()

    pred = factors(vocab, rank)
    succ = factors(vocab, rank)
    hidden = factors(batch, depth, rank)
    tokens, parents = empty_layout(batch, budget)
    build_dflash2_tree(
        ids.npu(), unary.npu(), hidden.npu(), roots.npu(), pred.npu(), succ.npu(), tokens, parents
    )
    # The operator ranks min(candidates, budget) children per parent row.
    width = min(candidates, budget)
    for row in range(batch):
        # Independently gather the root or previous level's candidates. Score
        # every edge on CPU, then expand the sorted rows best-first.
        parent_ids = torch.cat([roots[row].expand(1, candidates), ids[row, :-1]])
        left = pred[parent_ids.long()].float() * hidden[row, :, None, :].float()
        right = succ[ids[row].long()].float()
        correction = torch.einsum("dpr,dcr->dpc", left, right).bfloat16().float()
        scores = (unary[row, :, None, :].float() + correction).log_softmax(-1)
        # Rank on the device with the kernel's own topk: BF16-rounded scores
        # tie often, and the NPU and stable-sort tie orders disagree.
        values, slots = torch.topk(scores.npu(), width, dim=-1, sorted=True)
        values, slots = values.cpu(), slots.cpu()
        expected = reference_tree(
            ids[row].tolist(),
            values[..., :width].tolist(),
            slots[..., :width].tolist(),
            budget,
            width,
        )
        assert_tree_row(tokens, parents, row, expected)
