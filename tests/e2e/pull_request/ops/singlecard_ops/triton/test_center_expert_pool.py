# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-NPU numerical coverage for the TP pool reduction boundary.

Peer votes are an independent CPU reference, not HCCL emulation evidence.
An eight-rank service/Graph test is still required for production qualification.
"""

import pytest
import torch

from vllm_ascend.ops.triton.deepseek_expert_pool import route_experts


@pytest.mark.parametrize("rows", [4, 32, 128])
@pytest.mark.parametrize("suffix_experts", [0, 1, 6])
def test_center_pool_uses_peer_candidates_in_graph(rows, suffix_experts):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn((rows * 8, 384), generator=generator)
    bias = torch.randn(384, generator=generator) * 0.1
    roles = torch.full((rows * 8,), 2, dtype=torch.int32)
    roles[::8] = 1
    raw_scores = torch.log(torch.exp(logits) + 1).sqrt()
    order = torch.argsort(raw_scores + bias, dim=-1, descending=True, stable=True)
    votes = torch.zeros((rows * 8, 384), dtype=torch.int32)
    for row in range(rows * 8):
        count = 6 if roles[row] == 1 else suffix_experts
        votes[row, order[row, :count]] = 1
    allowed = votes.sum(dim=0) > 0
    # Check rank 3 so local offsets and candidates from both peers matter.
    start, end = 3 * rows, 4 * rows
    peer_votes = torch.cat((votes[:start], votes[end:])).sum(dim=0).to(torch.int32).npu()
    local_logits, local_roles = logits[start:end].npu(), roles[start:end].npu()
    local_bias = bias.npu()
    raw = torch.empty_like(local_logits)
    scratch = torch.empty(384, dtype=torch.int32, device="npu")

    def reduce_votes(local):
        return local + peer_votes

    def run():
        return route_experts(
            local_logits, local_roles, local_bias, raw, scratch, suffix_experts, 1.5, reduce_votes=reduce_votes
        )

    for _ in range(3):
        run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        weights, ids = run()
    for _ in range(2):
        graph.replay()
        torch.npu.synchronize()
        scores = raw_scores[start:end] + bias
        scores = scores.masked_fill((roles[start:end, None] == 2) & ~allowed[None, :], -float("inf"))
        expected_ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :6]
        expected_weights = raw_scores[start:end].gather(1, expected_ids)
        expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True).clamp_min(1e-20) * 1.5
        assert torch.equal(ids.cpu(), expected_ids.to(torch.int32))
        torch.testing.assert_close(weights.cpu(), expected_weights, rtol=2**-10, atol=2**-16)
