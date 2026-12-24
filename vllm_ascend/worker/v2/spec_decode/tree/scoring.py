# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model scoring adapters. Device tensors never determine host control flow."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def select_candidates(logits, width, *, keep_origin_chain=False):
    """Full-vocabulary normalized edge scores; IDs remain in the input vocab."""
    if logits.device.type == "npu":
        if logits.shape[-1] < 4096:
            from vllm_ascend.ops.triton.spec_decode.tree.fused_tree_ops import fused_select_candidates

            return fused_select_candidates(logits, width, keep_origin_chain=keep_origin_chain)
        from vllm_ascend.ops.triton.spec_decode.tree.topk_lse_v2 import (
            select_candidates_topk_lse_v2,
        )

        return select_candidates_topk_lse_v2(logits, width, keep_origin_chain=keep_origin_chain)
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
    return scores, ids, origin_child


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
        if self.model is not None:
            emb = self.model.markov_embed(ctx.frontier_tokens)
            emb_2d = emb.reshape(-1, emb.shape[-1])
            used_fused = False
            if logits.ndim == 3 and logits.shape[0] == 1 and logits.shape[1] == 1:
                inner = getattr(self.model, "model", None)
                head = getattr(inner, "markov_head", None) if inner is not None else None
                w2 = getattr(head, "markov_w2", None) if head is not None else None
                lp = getattr(self.model, "logits_processor", None)
                w2_w = getattr(w2, "weight", None)
                if (
                    w2 is not None
                    and getattr(w2, "bias", False) is None
                    and getattr(lp, "scale", None) == 1.0
                    and getattr(lp, "soft_cap", None) is None
                    and isinstance(w2_w, torch.Tensor)
                    and w2_w.ndim == 2
                    and w2_w.dtype == torch.bfloat16
                    and emb_2d.dtype == torch.bfloat16
                    and logits.dtype == torch.bfloat16
                    and emb_2d.is_contiguous()
                    and logits.stride(-1) == 1
                    and w2_w.shape[0] == logits.shape[-1]
                    and w2_w.shape[1] == emb_2d.shape[1]
                    and w2_w.device == emb_2d.device
                    and logits.device == emb_2d.device
                ):
                    logits = F.linear(emb_2d, w2_w, logits[0, 0]).view(*emb.shape[:-1], -1)
                    used_fused = True
            if not used_fused:
                bias = self.model.markov_bias(emb_2d)
                logits = logits + bias.view(*emb.shape[:-1], -1)
        scores, ids, origin = select_candidates(logits, state.width, keep_origin_chain=keep_origin_chain)
        if self.model is not None:
            ids = self.model.map_draft_to_target(ids)
        return CandidateLayer(scores, ids, origin)

    def update(self, state, ctx, num_added):
        if isinstance(ctx, CandidateLayer):
            return
        ctx.frontier_tokens = state.tokens[:, state.num_nodes : state.num_nodes + num_added]
