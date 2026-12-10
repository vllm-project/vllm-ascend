# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-NPU numerical coverage for the TP pool reduction boundary.

Peer votes are an independent CPU reference, not HCCL emulation evidence.
An eight-rank service/Graph test is still required for production qualification.
"""

import pytest
import torch

from vllm_ascend.ops.triton.deepseek_expert_pool import CONTRIBUTOR, RESTRICTED, route_experts


@pytest.mark.parametrize(
    "rows,suffix_experts,experts,top_k",
    [(rows, suffix, 384, 6) for rows in (4, 32, 128) for suffix in (0, 1, 6)] + [(16, 2, 112, 8)],
)
def test_center_pool_uses_peer_candidates_in_graph(rows, suffix_experts, experts, top_k):
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn((rows * 8, experts), generator=generator)
    bias = torch.randn(experts, generator=generator) * 0.1
    roles = torch.full((rows * 8,), RESTRICTED, dtype=torch.int32)
    roles[::8] = CONTRIBUTOR
    raw_scores = torch.log(torch.exp(logits) + 1).sqrt()
    order = torch.argsort(raw_scores + bias, dim=-1, descending=True, stable=True)
    votes = torch.zeros((rows * 8, experts), dtype=torch.int32)
    for row in range(rows * 8):
        count = top_k if roles[row] == CONTRIBUTOR else suffix_experts
        votes[row, order[row, :count]] = 1
    allowed = votes.sum(dim=0) > 0
    # Check rank 3 so local offsets and candidates from both peers matter.
    start, end = 3 * rows, 4 * rows
    peer_votes = torch.cat((votes[:start], votes[end:])).sum(dim=0).to(torch.int32).npu()
    local_logits, local_roles = logits[start:end].npu(), roles[start:end].npu()
    local_bias = bias.npu()
    raw = torch.empty_like(local_logits)
    scratch = torch.empty(experts, dtype=torch.int32, device="npu")

    def reduce_votes(local):
        return local + peer_votes

    def run():
        return route_experts(
            local_logits,
            local_roles,
            local_bias,
            raw,
            scratch,
            suffix_experts,
            1.5,
            reduce_votes=reduce_votes,
            top_k=top_k,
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
        scores = scores.masked_fill((roles[start:end, None] == RESTRICTED) & ~allowed[None, :], -float("inf"))
        expected_ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :top_k]
        expected_weights = raw_scores[start:end].gather(1, expected_ids)
        expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True).clamp_min(1e-20) * 1.5
        assert torch.equal(ids.cpu(), expected_ids.to(torch.int32))
        torch.testing.assert_close(weights.cpu(), expected_weights, rtol=2**-10, atol=2**-16)


def _native_weight_reference(
    logits,
    roles,
    bias,
    native_weights,
    native_ids,
    suffix_experts,
    scaling,
    renormalize,
    peer_votes,
    *,
    scoring_func="sigmoid",
):
    raw = logits.sigmoid() if scoring_func == "sigmoid" else torch.nn.functional.softplus(logits).sqrt()
    scores = raw + bias
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    local_votes = torch.zeros(logits.shape[1], dtype=torch.int32)
    for row, role in enumerate(roles.tolist()):
        if role == CONTRIBUTOR:
            anchor_ids = native_ids[row].long()
            anchor_ids = anchor_ids[(anchor_ids >= 0) & (anchor_ids < logits.shape[1])]
            local_votes[anchor_ids] += 1
        elif role == RESTRICTED:
            local_votes[order[row, :suffix_experts]] += 1

    allowed = local_votes + peer_votes > 0
    weights, ids = native_weights.clone(), native_ids.clone()
    top_k = ids.shape[1]
    if int(allowed.sum()) >= top_k:
        for row in torch.where(roles == RESTRICTED)[0].tolist():
            chosen = order[row, allowed[order[row]]][:top_k]
            chosen_weights = raw[row, chosen]
            if renormalize:
                chosen_weights = chosen_weights / chosen_weights.sum().clamp_min(1e-20)
            ids[row] = chosen.to(ids.dtype)
            weights[row] = chosen_weights * scaling
    return weights, ids, local_votes


@pytest.mark.parametrize(
    "rows,experts,top_k,renormalize,id_dtype,weight_dtype,rtol,atol",
    [
        (8, 256, 8, True, torch.int32, torch.float32, 2**-10, 2**-16),
        (16, 112, 16, False, torch.int32, torch.float32, 2**-10, 2**-16),
        (8, 256, 8, True, torch.int64, torch.float16, 2**-9, 2**-9),
        (16, 112, 16, False, torch.int64, torch.bfloat16, 2**-6, 2**-6),
    ],
)
def test_glm_pool_sigmoid_routes_with_peer_votes(rows, experts, top_k, renormalize, id_dtype, weight_dtype, rtol, atol):
    logits = torch.linspace(-2, 2, experts).repeat(rows, 1)
    logits[:, top_k - 1] = 0.65
    roles = torch.zeros(rows, dtype=torch.int32)
    roles[:3] = torch.tensor([CONTRIBUTOR, RESTRICTED, RESTRICTED])
    # Preserve the native order and bit-exact weights even when the fused
    # ranking disagrees with this caller-provided route.
    native_ids = torch.arange(top_k - 1, -1, -1, dtype=id_dtype).repeat(rows, 1)
    if id_dtype == torch.int64:
        native_ids[0, -1] = 1 << 32  # Must not wrap to expert 0 when narrowing.
    native_weights = torch.linspace(0.01, 0.08, top_k).to(weight_dtype).repeat(rows, 1)
    peer_id = experts // 2
    bias = torch.zeros(experts)
    bias[peer_id] = 0.27
    peer_votes = torch.zeros(experts, dtype=torch.int32)
    peer_votes[peer_id] = 1
    expected_weights, expected_ids, expected_local = _native_weight_reference(
        logits, roles, bias, native_weights, native_ids, 1, 1.5, renormalize, peer_votes
    )
    # The bias raises the peer above the local expert, while the selected
    # weight is based on the raw sigmoid score.
    assert expected_local[peer_id].item() == 0
    assert expected_ids[1, 1].item() == peer_id
    assert expected_weights[1, 1] < expected_weights[1, 2]

    logits_npu, roles_npu, bias_npu = logits.npu(), roles.npu(), bias.npu()
    scratch = torch.full((experts,), -1, dtype=torch.int32, device="npu")
    peer_votes_npu = peer_votes.npu()
    outputs = route_experts(
        logits_npu,
        roles_npu,
        bias_npu,
        torch.empty_like(logits_npu),
        scratch,
        1,
        1.5,
        reduce_votes=lambda votes: votes + peer_votes_npu,
        top_k=top_k,
        scoring_func="sigmoid",
        renormalize=renormalize,
        native_weights=native_weights.npu(),
        native_ids=native_ids.npu(),
    )
    weights, ids = (result.cpu() for result in outputs)
    assert weights.dtype == weight_dtype and ids.dtype == id_dtype
    assert torch.equal(scratch.cpu(), expected_local)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(weights[roles != RESTRICTED], native_weights[roles != RESTRICTED])
    torch.testing.assert_close(weights, expected_weights, rtol=rtol, atol=atol)


def test_glm_pool_underfull_suffix_preserves_native_route():
    experts, top_k = 112, 16
    logits = torch.linspace(-2, 2, experts, device="npu").repeat(4, 1)
    roles = torch.tensor([RESTRICTED, 0, RESTRICTED, 0], dtype=torch.int32, device="npu")
    bias = torch.zeros(experts, device="npu")
    votes = torch.empty(experts, dtype=torch.int32, device="npu")
    native_ids = torch.arange(top_k, dtype=torch.int32, device="npu").repeat(4, 1)
    native_weights = torch.linspace(0.01, 0.1, top_k, device="npu").repeat(4, 1)
    weights, ids = route_experts(
        logits,
        roles,
        bias,
        torch.empty_like(logits),
        votes,
        1,
        1.5,
        top_k=top_k,
        scoring_func="sigmoid",
        native_weights=native_weights,
        native_ids=native_ids,
    )
    assert torch.count_nonzero(votes).item() == 1
    assert torch.equal(ids.cpu(), native_ids.cpu())
    assert torch.equal(weights.cpu(), native_weights.cpu())


@pytest.mark.parametrize("scoring_func", ["sigmoid", "sqrtsoftplus"])
def test_center_pool_graph_replays_updated_roles(scoring_func):
    rows, experts, top_k = 8, 256, 8
    logits = torch.linspace(-2, 2, experts).repeat(rows, 1)
    bias = torch.zeros(experts)
    native_ids = torch.arange(rows * top_k, dtype=torch.int32).reshape(rows, top_k)
    native_weights = torch.linspace(0.01, 0.08, top_k).repeat(rows, 1)
    zero_votes = torch.zeros(experts, dtype=torch.int32)
    logits_npu, bias_npu = logits.npu(), bias.npu()
    native_weights_npu, native_ids_npu = native_weights.npu(), native_ids.npu()
    capture_roles = torch.zeros(rows, dtype=torch.int32, device="npu")
    capture_raw = torch.empty_like(logits_npu)
    capture_votes = torch.empty_like(zero_votes, device="npu")
    eager_raw = torch.empty_like(capture_raw)
    eager_votes = torch.empty_like(capture_votes)

    def run(roles, raw_scores, votes):
        return route_experts(
            logits_npu,
            roles,
            bias_npu,
            raw_scores,
            votes,
            1,
            1.5,
            top_k=top_k,
            scoring_func=scoring_func,
            native_weights=native_weights_npu,
            native_ids=native_ids_npu,
        )

    for _ in range(3):
        run(capture_roles, capture_raw, capture_votes)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_weights, graph_ids = run(capture_roles, capture_raw, capture_votes)

    # Move both the anchor and the suffix across replays to exercise a new
    # ballot and ensure that the previous pool is cleared on every replay.
    for role_values in (
        [CONTRIBUTOR, RESTRICTED, RESTRICTED, 0, 0, 0, 0, 0],
        [0, 0, 0, CONTRIBUTOR, RESTRICTED, RESTRICTED, 0, 0],
        [0] * rows,
    ):
        roles = torch.tensor(role_values, dtype=torch.int32)
        roles_npu = roles.npu()
        capture_roles.copy_(roles_npu)
        graph.replay()
        eager_weights, eager_ids = run(roles_npu, eager_raw, eager_votes)
        torch.npu.synchronize()

        expected_weights, expected_ids, expected_votes = _native_weight_reference(
            logits, roles, bias, native_weights, native_ids, 1, 1.5, True, zero_votes, scoring_func=scoring_func
        )
        weights, ids, votes = graph_weights.cpu(), graph_ids.cpu(), capture_votes.cpu()
        assert torch.equal(ids, eager_ids.cpu()) and torch.equal(ids, expected_ids)
        assert torch.equal(votes, eager_votes.cpu()) and torch.equal(votes, expected_votes)
        torch.testing.assert_close(weights, eager_weights.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=2**-10, atol=2**-16)
