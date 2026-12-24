# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One topology builder; model adapters supply only edge scores and state."""

from dataclasses import dataclass

import torch

from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout, finalize_tree_layout_from_state
from vllm_ascend.worker.v2.spec_decode.tree.scoring import (
    IndependentScorer,
    MarkovScorer,
)

_MAX_FUSED_WIDTH = 16


@dataclass
class TreeBuildState:
    """Per-build device buffers; ``width`` and ``num_nodes`` are host ints.

    Nodes use one-based IDs, with zero reserved for the root. Token and depth
    buffers omit the root; parent and path-score buffers include it.
    """

    tokens: torch.Tensor
    depths: torch.Tensor
    parents: torch.Tensor
    path_scores: torch.Tensor
    frontier: torch.Tensor
    width: int
    num_nodes: int = 0


class TreeBuilder:
    """Shared level selection, ancestor-closed pruning and workspace ownership.

    Device tensors contain all topology/scoring state. Depth, width and buffer
    capacities are host integers. One builder is serialized across rounds;
    prepare_for_capture freezes its backing storage before graph capture.
    Expansion uses cumulative log probability and stable pool order on ties.
    Each scorer supplies a default depth penalty for global pruning; callers
    may override it with the shared tree policy.
    """

    def __init__(self, budget, topk, scorer=None, *, depth_penalty=None, keep_origin_chain=False):
        if budget < 1 or topk < 1:
            raise ValueError("Tree budget and topk must be positive")
        self.budget, self.topk = budget, topk
        self.scorer = scorer if scorer is not None else IndependentScorer()
        if depth_penalty is None:
            # New scorer adapters expose ``default_depth_penalty``. Keep the
            # old attribute as a fallback for third-party adapters.
            depth_penalty = getattr(self.scorer, "default_depth_penalty", None)
            if depth_penalty is None:
                depth_penalty = getattr(self.scorer, "depth_penalty", 0.0)
        if depth_penalty < 0:
            raise ValueError("Tree depth penalty must preserve ancestor-first priority")
        self.depth_penalty = depth_penalty
        self.keep_origin_chain = keep_origin_chain
        self.num_selected_nodes = 0
        self._scratch_reqs = self._scratch_vocab = self._scratch_spec = 0
        self._tokens_buf = self._depths_buf = self._parents_buf = None
        self._path_scores_buf = self._frontier_buf = None
        self._node_arange = self._selection_buf = None
        self._scratch_frozen = False

    def prepare_for_capture(
        self,
        num_reqs: int,
        vocab: int,
        spec_num: int,
        device: torch.device,
    ) -> None:
        """Reserve topology and scoring buffers before capturing any graphs.

        The caller supplies the maximum batch size and the model's fixed
        vocabulary, depth and device. Subsequent builds must stay within these
        bounds. Freezing after preparation keeps captured addresses stable.
        This method prepares resources; it does not enable graph execution.
        """
        self._ensure_scratch(num_reqs, vocab, spec_num, device)
        self._scratch_frozen = True

    def _frontier_width(self, vocab: int) -> int:
        return min(self.topk, vocab, self.budget)

    def workspace_tensors(self):
        """Expose owned storage for graph accounting, without device reads."""
        buffers = (
            self._tokens_buf,
            self._depths_buf,
            self._parents_buf,
            self._path_scores_buf,
            self._frontier_buf,
            self._node_arange,
            self._selection_buf,
        )
        return tuple(buffer for buffer in buffers if buffer is not None) + self.scorer.workspace_tensors()

    def _pool_capacity(self, width: int, spec_num: int) -> int:
        return width * spec_num

    def _ensure_scratch(
        self,
        num_reqs: int,
        vocab: int,
        spec_num: int,
        device: torch.device,
    ) -> None:
        if self._scratch_frozen:
            if (
                num_reqs > self._scratch_reqs
                or vocab > self._scratch_vocab
                or spec_num > self._scratch_spec
                or self._tokens_buf.device != device
            ):
                raise ValueError("Tree build exceeds its captured workspace capacity")
            return
        grow = (
            self._tokens_buf is None
            or num_reqs > self._scratch_reqs
            or vocab > self._scratch_vocab
            or spec_num > self._scratch_spec
            or self._tokens_buf.device != device
        )
        if grow:
            self._scratch_reqs = max(num_reqs, self._scratch_reqs)
            self._scratch_vocab = max(vocab, self._scratch_vocab)
            self._scratch_spec = max(spec_num, self._scratch_spec)
            r = self._scratch_reqs
            w = self._frontier_width(self._scratch_vocab)
            capacity = self._pool_capacity(w, self._scratch_spec)
            max_nodes = capacity + 1
            self._tokens_buf = torch.empty((r, capacity), dtype=torch.long, device=device)
            self._depths_buf = torch.empty((r, capacity), dtype=torch.long, device=device)
            self._parents_buf = torch.empty((r, max_nodes), dtype=torch.long, device=device)
            self._path_scores_buf = torch.empty((r, max_nodes), dtype=torch.float32, device=device)
            self._frontier_buf = torch.empty((r, w), dtype=torch.long, device=device)
            self._node_arange = torch.arange(max_nodes + 1, device=device, dtype=torch.long)

            self._selection_buf = torch.empty((r, w), dtype=torch.long, device=device)
            self.scorer.reserve(r, max_nodes, device)

    def _expand_layer(self, state, layer, child_depth, origin_candidate):
        r, width = state.tokens.shape[0], state.width
        scores = layer.scores
        tokens = layer.token_ids
        if scores.shape[1] == 1:
            scores = scores.expand(-1, width, -1)
        elif scores.shape[1] != width:
            raise ValueError(f"tree scorer returned {scores.shape[1]} parents for frontier width {width}")
        if tokens.shape[1] == 1:
            tokens = tokens.expand(-1, width, -1)
        elif tokens.shape[1] != width:
            raise ValueError(f"tree scorer returned {tokens.shape[1]} token parents for frontier width {width}")
        child_width = scores.shape[-1]
        if tokens.shape[-1] != child_width:
            raise ValueError("tree scorer returned mismatched score/token candidate widths")
        live = 1 if child_depth == 1 else width
        fast = type(self.scorer) is MarkovScorer and child_width == width
        if fast and not self.keep_origin_chain and scores.device.type == "npu" and width <= _MAX_FUSED_WIDTH:
            from vllm_ascend.ops.triton.spec_decode.tree.expand import expand_tree_layer_triton

            selection = self._selection_buf[:r, :width]
            expand_tree_layer_triton(
                scores,
                tokens,
                state.path_scores,
                state.frontier,
                state.tokens,
                state.depths,
                state.parents,
                selection,
                live,
                state.num_nodes,
                child_depth,
                use_strided=True,
            )
            start = state.num_nodes + 1
            return self._node_arange[start : start + width].unsqueeze(0).expand(r, -1), selection
        candidate_count = child_width
        if fast:
            # The root supplies exactly width candidates. Stable sorting
            # ranks even its -inf entries ahead of all masked parent rows.
            parent_scores = state.path_scores.gather(1, state.frontier[:, :live])
            flat = (parent_scores.unsqueeze(-1) + scores[:, :live]).reshape(r, -1)
            tokens = tokens[:, :live]
            selected = flat.argsort(dim=-1, descending=True, stable=True)[:, :width]
        else:
            parent_scores = state.path_scores.gather(1, state.frontier)
            valid = (torch.arange(width, device=scores.device) < live).unsqueeze(-1).expand(width, candidate_count)
            flat = (parent_scores.unsqueeze(-1) + scores).masked_fill(~valid[None], float("-inf")).reshape(r, -1)
            selected = flat.argsort(dim=-1, descending=True, stable=True)[:, :width].clone()
        if self.keep_origin_chain:
            present = (selected == origin_candidate[:, None]).any(-1)
            selected[:, -1] = torch.where(present, selected[:, -1], origin_candidate)
        start = state.num_nodes + 1
        state.tokens[:, state.num_nodes : state.num_nodes + width] = tokens.reshape(r, -1).gather(1, selected)
        state.depths[:, state.num_nodes : state.num_nodes + width] = child_depth
        state.parents[:, start : start + width] = state.frontier.gather(1, selected // candidate_count)
        state.path_scores[:, start : start + width] = flat.gather(1, selected)
        start = state.num_nodes + 1
        frontier = self._node_arange[start : start + width].unsqueeze(0).expand(r, -1)
        return frontier, selected

    def build(
        self,
        draft_logits,
        out: TreeLayout,
        *,
        root_token_ids,
        draft_hidden=None,
        draft_candidate_ids=None,
    ):
        r, depth, vocab = draft_logits.shape
        width = self._frontier_width(vocab)
        capacity = self._pool_capacity(width, depth)
        if self.keep_origin_chain and self.budget < depth:
            raise ValueError("Keeping the complete origin chain requires budget >= depth")
        self._ensure_scratch(r, vocab, depth, draft_logits.device)
        state = TreeBuildState(
            self._tokens_buf[:r, :capacity],
            self._depths_buf[:r, :capacity],
            self._parents_buf[:r, : capacity + 1],
            self._path_scores_buf[:r, : capacity + 1],
            self._frontier_buf[:r, :width],
            width,
        )
        if type(self.scorer) is MarkovScorer:
            # Every pool slot is overwritten before use. Only the root has
            # a live score when expansion begins.
            state.path_scores[:, :1].zero_()
        else:
            state.tokens.fill_(-1)
            state.depths.zero_()
            state.parents.zero_()
            state.path_scores.zero_()
        state.frontier.zero_()
        ctx = self.scorer.prepare(
            state,
            draft_logits,
            root_token_ids,
            draft_hidden,
            keep_origin_chain=self.keep_origin_chain,
            candidate_ids=draft_candidate_ids,
        )
        origin_pools = []
        origin_frontier = (
            torch.zeros(r, dtype=torch.long, device=draft_logits.device) if self.keep_origin_chain else None
        )
        for slot in range(depth):
            layer = self.scorer.score(state, ctx, slot, self.keep_origin_chain)
            origin_candidate = None
            if self.keep_origin_chain:
                child = layer.origin_child.expand(-1, width).gather(1, origin_frontier[:, None])[:, 0]
                origin_candidate = origin_frontier * layer.scores.shape[-1] + child
            state.frontier, selected = self._expand_layer(state, layer, slot + 1, origin_candidate)
            if self.keep_origin_chain:
                origin_frontier = (selected == origin_candidate[:, None]).long().argmax(-1)
                origin_pools.append(state.frontier.gather(1, origin_frontier[:, None])[:, 0])
            self.scorer.update(state, ctx, width)
            state.num_nodes += width
        num_nodes = min(self.budget, state.num_nodes)
        priority = state.path_scores[:, 1 : state.num_nodes + 1]
        if self.depth_penalty:
            priority = priority - self.depth_penalty * state.depths[:, : state.num_nodes].float()
        if self.keep_origin_chain:
            priority = priority.clone()
            priority.scatter_(1, torch.stack(origin_pools, dim=1) - 1, float("inf"))
        self.num_selected_nodes = num_nodes
        return finalize_tree_layout_from_state(
            out,
            priority,
            state.tokens,
            state.depths,
            state.parents,
            num_nodes,
        )
