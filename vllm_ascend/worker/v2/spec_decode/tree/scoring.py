# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parent-conditioned DSpark scores for the shared best-first search."""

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


def select_candidates(logits, width, *, bias=None):
    """Full-vocabulary normalized edge scores; IDs remain in the input vocab."""
    x = logits if bias is None else logits + bias
    x = torch.nan_to_num(x, nan=-torch.inf, posinf=-torch.inf, neginf=-torch.inf)
    vals, ids = x.topk(width, dim=-1, largest=True, sorted=True)
    lse = torch.logsumexp(x.float(), dim=-1, keepdim=True)
    empty = vals[..., :1] == -torch.inf
    scores = vals.float() - lse.masked_fill(empty, 0.0)
    return scores.masked_fill(empty, -torch.inf), ids.masked_fill(empty, 0)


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

    def populate(self, model, logits, roots):
        parents = roots.reshape(-1, 1)
        for depth, keep in enumerate(self.capacities):
            emb = model.markov_embed(parents)
            bias = model.markov_bias(emb.flatten(0, 1)).view(*parents.shape, -1)
            scores, ids = select_candidates(logits[:, depth, None, :], self.width, bias=bias)
            _pack_level(self, depth, scores, model.map_draft_to_target(ids))
            parents = self.ids[: logits.shape[0], depth, :keep]


def _pack_level(table, depth, scores, tokens):
    """Retain the level's best paths, with stable ties by parent and then child rank."""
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
