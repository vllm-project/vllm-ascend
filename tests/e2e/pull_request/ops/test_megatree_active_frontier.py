# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Full DFlash2 score-to-tree regression, including a multi-program frontier."""

import torch

from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_dflash2_tree


def _score_inputs(batch, *, dense_rank):
    depth, candidates, rank, vocab = 7, 64, 256, 193
    ids = (torch.arange(batch * depth * candidates).reshape(batch, depth, candidates) * 17 + 5) % vocab
    roots = (torch.arange(batch) * 13 + 191) % vocab
    predecessor = torch.zeros(vocab, rank)
    successor = torch.zeros_like(predecessor)
    hidden = torch.zeros(batch, depth, rank)
    # Include the final rank element so the full pack/bmm path is exercised.
    active = range(rank) if dense_rank else (0, 17, 128, 255)
    for column in active:
        for token in range(vocab):
            predecessor[token, column] = (1 if (token * 3 + column * 5) % 7 < 3 else -1) * (
                0.125 if column % 3 else 0.0625
            )
            successor[token, column] = (1 if (token * 7 + column * 3) % 11 < 5 else -1) * (
                0.125 if column % 5 else 0.0625
            )
        for request in range(batch):
            for level in range(depth):
                hidden[request, level, column] = (1 if (request + level * 3 + column) % 5 < 2 else -1) * (
                    0.25 if column % 2 else 0.125
                )
    unary = torch.empty(batch, depth, candidates)
    for level in range(depth):
        unary[:, level, 0] = 0
        for child in range(1, candidates):
            unary[:, level, child] = -6 - child * 0.25 - level * 0.5
    return ids, unary, hidden.bfloat16(), roots, predecessor.bfloat16(), successor.bfloat16()


def test_full_scores_do_not_select_unemitted_parent():
    # Preserve the sequence that exposed self-parent node 8 at batch 64.
    # Unary margins dominate the bounded correction: follow child 0 through
    # all seven depths, then choose the root's second child at budget 8.
    for batch, dense_rank, budget, padding in ((1, True, 7, 0), (2, False, 8, 3), (64, False, 8, 0)):
        host = _score_inputs(batch, dense_rank=dense_rank)
        ids = host[0]
        expected_tokens = ids[:, :, 0]
        expected_parents = torch.tensor([-1, *range(7)], dtype=torch.int32).expand(batch, -1)
        if budget == 8:
            expected_tokens = torch.cat((expected_tokens, ids[:, :1, 1]), dim=1)
            expected_parents = torch.cat((expected_parents, torch.zeros(batch, 1, dtype=torch.int32)), dim=1)
        inputs = [value.to("npu") for value in host]
        backing = torch.full((batch, budget + padding), -31337, dtype=torch.int64, device="npu")
        tokens = backing[:, :budget]
        parents = torch.full((batch, budget + 1), -1, dtype=torch.int32, device="npu")
        build_dflash2_tree(*inputs, tokens, parents)
        torch.npu.synchronize()
        actual_tokens, actual_parents = tokens.cpu(), parents.cpu()
        torch.testing.assert_close(actual_tokens, expected_tokens, rtol=0, atol=0)
        torch.testing.assert_close(actual_parents, expected_parents, rtol=0, atol=0)
        # A parent must already have been emitted; neither self nor a future
        # node can own a frontier row, even if an inactive lane ties the max.
        assert torch.all((actual_parents[:, 1:] >= 0) & (actual_parents[:, 1:] < torch.arange(1, budget + 1)))
        if padding:
            assert torch.all(backing[:, budget:].cpu() == -31337)
