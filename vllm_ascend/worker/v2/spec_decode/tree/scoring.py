# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model scoring adapters. Device tensors never determine host control flow."""

from dataclasses import dataclass
from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def best_first_capacities(budget: int, topk: int, depth: int) -> tuple[int, ...]:
    """Maximum possible number of selected paths at each non-root depth.

    A level of j nodes needs at least ceil(j / K) parents, and recursively
    their ancestors. Only the root is free. Bound the next search by the
    previous level's capacity times K, starting with the single root.
    """
    capacities = []
    parents = 1
    for level in range(1, depth + 1):
        for j in range(min(budget, parents * topk), -1, -1):
            required, nodes = 0, j
            for _ in range(level):
                required += nodes
                nodes = (nodes + topk - 1) // topk
            if required <= budget:
                capacities.append(j)
                parents = j
                break
    return tuple(capacities)


def select_candidates(logits, width, *, keep_origin_chain=False, bias=None):
    """Full-vocabulary normalized edge scores; IDs remain in the input vocab."""
    if logits.device.type == "npu":
        if logits.shape[-1] < 4096:
            from vllm_ascend.ops.triton.spec_decode.tree.fused_tree_ops import fused_select_candidates

            if bias is not None:
                logits = logits + bias
            return fused_select_candidates(logits, width, keep_origin_chain=keep_origin_chain)
        from vllm_ascend.ops.triton.spec_decode.tree.topk_lse_v2 import (
            select_candidates_topk_lse_v2,
        )

        return select_candidates_topk_lse_v2(logits, width, keep_origin_chain=keep_origin_chain, bias=bias)
    if bias is not None:
        logits = logits + bias
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    scores, ids = log_probs.topk(width, dim=-1)
    if keep_origin_chain:
        origin = logits.argmax(-1)
        present = (ids == origin.unsqueeze(-1)).any(-1)
        ids[..., -1] = torch.where(present, ids[..., -1], origin)
        scores[..., -1] = log_probs.gather(-1, ids[..., -1:])[..., 0]
        origin_child = (ids == origin.unsqueeze(-1)).long().argmax(-1)
    else:
        origin_child = None
    empty = logits.amax(dim=-1, keepdim=True) == -torch.inf
    return scores.masked_fill(empty, -torch.inf), ids.masked_fill(empty, 0), origin_child


@dataclass
class CandidateLayer:
    scores: torch.Tensor
    token_ids: torch.Tensor
    origin_child: torch.Tensor | None = None


class IndependentScorer:
    """DFlash depth logits without a correction head."""

    name = "independent"
    # Preserve the original prefix/DFlash pruning preference for shallow nodes.
    # This biases global selection only, never edge normalization or expansion.
    default_depth_penalty = 0.2
    # Kept for callers that inspected the scorer-specific setting directly.
    depth_penalty = default_depth_penalty

    def reserve(self, num_reqs, num_nodes, device):
        pass

    def workspace_tensors(self):
        return ()

    def prepare(self, state, logits, roots, hidden, *, keep_origin_chain=False, candidate_ids=None):
        # Independent depths share no parent state. Score them in one batch,
        # preserving the original DFlash kernel count and contiguous inputs.
        scores, ids, origin = select_candidates(logits, state.width, keep_origin_chain=keep_origin_chain)
        return CandidateLayer(scores, ids, origin)

    def score(self, state, ctx, depth_slot, keep_origin_chain):
        scores, ids = ctx.scores[:, depth_slot], ctx.token_ids[:, depth_slot]
        origin = None if ctx.origin_child is None else ctx.origin_child[:, depth_slot]
        return CandidateLayer(scores.unsqueeze(1), ids.unsqueeze(1), None if origin is None else origin.unsqueeze(1))

    def update(self, state, ctx, num_added):
        pass


@dataclass
class MarkovContext:
    logits: torch.Tensor
    frontier_tokens: torch.Tensor


class MarkovScorer(IndependentScorer):
    """DSpark correction in draft vocabulary, followed by target-ID mapping."""

    name = "markov"
    default_depth_penalty = 0.0
    depth_penalty = default_depth_penalty

    def __init__(self, model):
        self.model = model

    def prepare(self, state, logits, roots, hidden, *, keep_origin_chain=False, candidate_ids=None):
        if self.model is None:
            # Without a correction head every depth is independent.
            return super().prepare(state, logits, roots, hidden, keep_origin_chain=keep_origin_chain)
        return MarkovContext(logits, roots.unsqueeze(1))

    def score(self, state, ctx, depth_slot, keep_origin_chain):
        if isinstance(ctx, CandidateLayer):
            return super().score(state, ctx, depth_slot, keep_origin_chain)
        logits = ctx.logits[:, depth_slot].unsqueeze(1)
        bias = None
        if self.model is not None:
            emb = self.model.markov_embed(ctx.frontier_tokens)
            emb_2d = emb.reshape(-1, emb.shape[-1])
            # Preserve projection rounding. Only the subsequent add is fused.
            bias = self.model.markov_bias(emb_2d).view(*emb.shape[:-1], -1)
            if getattr(getattr(logits, "device", None), "type", None) != "npu":
                logits = logits + bias
                bias = None
        scores, ids, origin = select_candidates(logits, state.width, keep_origin_chain=keep_origin_chain, bias=bias)
        if self.model is not None:
            ids = self.model.map_draft_to_target(ids)
        return CandidateLayer(scores, ids, origin)

    def update(self, state, ctx, num_added):
        if isinstance(ctx, CandidateLayer):
            return
        ctx.frontier_tokens = state.tokens[:, state.num_nodes : state.num_nodes + num_added]


@dataclass
class BestFirstTable:
    """Fixed, batch-major workspace. Each slot represents a path, even for duplicate IDs."""

    capacities: tuple[int, ...]
    width: int
    ids: torch.Tensor
    paths: torch.Tensor
    values: torch.Tensor
    slots: torch.Tensor
    child_counts: torch.Tensor

    @classmethod
    def allocate(cls, requests, budget, width, depth, device):
        capacities = best_first_capacities(budget, width, depth)
        c = max(16, 1 << (max(capacities) - 1).bit_length())
        shape = (requests, depth, c)
        return cls(
            capacities,
            width,
            torch.empty(shape, device=device, dtype=torch.long),
            torch.empty(shape, device=device, dtype=torch.float32),
            torch.empty((*shape, width), device=device, dtype=torch.float32),
            torch.empty((*shape, width), device=device, dtype=torch.int32),
            torch.empty(shape, device=device, dtype=torch.int32),
        )

    def workspace_tensors(self):
        return self.ids, self.paths, self.values, self.slots, self.child_counts

    def populate(self, scorer, logits, roots, hidden, candidate_ids):
        """Score one rectangular frontier at a time using the existing DSpark arithmetic."""
        if logits.device.type == "npu":
            from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import pack_best_first_level
        else:
            pack_best_first_level = _pack_level_torch

        r = logits.shape[0]
        ctx = scorer.prepare(self, logits, roots, hidden, candidate_ids=candidate_ids)
        parents = 1
        for depth, keep in enumerate(self.capacities):
            layer = scorer.score(self, ctx, depth, False)
            scores = layer.scores.expand(-1, parents, -1)
            tokens = layer.token_ids.expand(-1, parents, -1)
            pack_best_first_level(self, depth, scores, tokens)
            if isinstance(ctx, MarkovContext):
                ctx.frontier_tokens = self.ids[:r, depth, :keep]
            parents = keep


def _pack_level_torch(table, depth, scores, tokens):
    """CPU equivalent of the rectangular stable selection and inverse slot map."""
    r, parents, _ = scores.shape
    keep = table.capacities[depth]
    prefix = table.paths[:r, depth - 1, :parents, None] if depth else scores.new_zeros((r, 1, 1))
    live = (prefix > -torch.inf) & (scores > -torch.inf)
    paths = (prefix + scores).clamp_min(torch.finfo(torch.float32).min).masked_fill(~live, -torch.inf)
    flat = paths.flatten(1)
    picks = flat.argsort(dim=1, descending=True, stable=True)[:, :keep]
    selected = flat.gather(1, picks)
    valid = selected > -torch.inf
    table.paths[:r, depth, :keep] = selected
    table.ids[:r, depth, :keep] = tokens.flatten(1).gather(1, picks).masked_fill(~valid, 0)
    slots = table.slots[:r, depth].fill_(-1)[:, :parents]
    ranks = torch.arange(keep, dtype=torch.int32, device=scores.device).expand(r, -1)
    slots.flatten(1).scatter_(1, picks, ranks.masked_fill(~valid, -1))
    table.values[:r, depth].fill_(-torch.inf)[:, :parents] = scores.masked_fill(slots < 0, -torch.inf)
    table.child_counts[:r, depth] = (table.slots[:r, depth] >= 0).sum(-1)
