# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Comb-tree topologies and hardware-tile-aligned batch-global tree planner.

Design rationale:
  1. Multi-level Comb trees (a main spine plus rank-2 side-branches off depths
     ``0..3``) remain linear in size (fitting Ascend's ``T_MAX = 16`` per-request
     limit) while covering mid-chain rejections missed by depth-0-only forks.
  2. Ascend MatMulV3 exhibits discrete M-tile plateaus and cliffs across total
     verified batch tokens ``M``. Uniformly expanding every request crosses
     multiple tile waves at medium/high concurrency, whereas pinning ``M`` to a
     measured tile plateau (or ``6 * B`` zero-extra-token reallocation at
     ``B = 32``) keeps linear-layer latency flat.
  3. Given a batch token budget ``m_budget``, expected accepted tokens equals
     ``B + sum_{u in S} prod_{v in path(u)} p_draft(v)``. Greedily selecting the
     top ``m_budget - B`` prefix-closed candidate nodes globally allocates tree
     branches to uncertain requests while keeping confident requests as plain
     chains (flagged via ``is_branched`` for hybrid attention routing).
"""

from dataclasses import dataclass

import torch

from vllm_ascend.worker.v2.spec_decode.tree.shapes import (
    D_MAX,
    T_MAX,
    ancestor_table,
    validate_tree,
)

# Default Ascend 950DT (A5) BF16 MatMulV3 tile-aligned batch budgets by batch size B.
DEFAULT_TILE_BUDGETS: dict[int, int] = {
    1: 16,
    8: 56,
    16: 108,
    32: 192,
}


def select_tile_budget(
    batch_size: int,
    max_spec_tokens: int = T_MAX - 1,
    *,
    tile_budgets: dict[int, int] | None = None,
    budget_override: int | None = None,
) -> int:
    """Return a hardware-tile-aligned total token budget ``M`` for ``batch_size``.

    Args:
        batch_size: Number of active decode requests ``B`` (must be >= 0).
        max_spec_tokens: Maximum draft tokens allowed per request.
        tile_budgets: Optional hardware-specific ``{B: M}`` override map.
        budget_override: Explicit total token budget ``M`` override.
    """
    if batch_size < 0:
        raise ValueError(f"batch_size must be non-negative, got {batch_size}")
    if batch_size == 0:
        return 0
    if max_spec_tokens < 0:
        raise ValueError(f"max_spec_tokens must be non-negative, got {max_spec_tokens}")

    budgets = DEFAULT_TILE_BUDGETS if tile_budgets is None else tile_budgets
    if budget_override is not None:
        m = budget_override
    elif batch_size in budgets:
        m = budgets[batch_size]
    elif batch_size <= 8:
        m = min(56, 6 * batch_size + 8)
    elif batch_size <= 16:
        m = min(108, 6 * batch_size + 12)
    else:
        m = 6 * batch_size

    max_allowed = batch_size * (1 + min(max_spec_tokens, T_MAX - 1))
    return max(batch_size, min(m, max_allowed))


def comb_tree(
    main_depth: int = 5,
    side_lens: tuple[int, ...] = (3, 3, 2, 2),
    *,
    t_max: int = T_MAX,
) -> list[int]:
    """Return the DFS-ordered parent list for a multi-level Comb tree.

    Examples:
        - ``comb_tree(5, (2, 2, 1, 0))`` -> 11 tokens (1 root + 5 spine + 5 side)
        - ``comb_tree(5, (3, 3, 2, 2))`` -> 16 tokens (1 root + 5 spine + 10 side)
    """
    if main_depth < 1:
        raise ValueError(f"main_depth must be >= 1, got {main_depth}")
    parent = [-1]
    spine_pos = [0]
    for _ in range(main_depth):
        parent.append(spine_pos[-1])
        spine_pos.append(len(parent) - 1)

    # Emit side branches from deepest spine node back to root so the resulting
    # parent array is in strict DFS pre-order (no backtracking into closed subtrees).
    for d in range(len(side_lens) - 1, -1, -1):
        slen = side_lens[d]
        if slen < 0:
            raise ValueError(f"side branch length at depth {d} must be non-negative, got {slen}")
        if slen == 0:
            continue
        if d >= main_depth:
            raise ValueError(f"side branch depth {d} >= main_depth {main_depth}")
        cur_parent = spine_pos[d]
        for _ in range(slen):
            parent.append(cur_parent)
            cur_parent = len(parent) - 1

    if len(parent) > t_max:
        raise ValueError(f"comb_tree has {len(parent)} tokens > t_max={t_max}")
    return parent


@dataclass
class BatchTreePlan:
    """Packed ragged tree metadata for one verification step."""

    draft_tokens: torch.Tensor  # [M] int64 (token id per node, including root)
    parent: torch.Tensor  # [M] int32 request-relative parent (-1 for roots)
    query_start_loc: torch.Tensor  # [B + 1] int32 cumulative token counts
    ancestors: torch.Tensor  # [M, D_MAX] int32 request-relative ancestor table
    depth: torch.Tensor  # [M] int32 depth (= RoPE offset relative to root)
    tree_mask_i8: torch.Tensor  # [M, T_MAX] int8 (1=ancestor/self, 0=masked)
    is_branched: torch.Tensor  # [B] bool (False = plain chain)


def plan_batch_trees(
    root_tokens: list[int],
    candidates_per_req: list[list[tuple[float, int, int, int]]],
    m_budget: int,
    *,
    t_max: int = T_MAX,
    max_depth: int = D_MAX,
) -> BatchTreePlan:
    """Allocate ``m_budget - B`` draft slots globally across ``B`` requests.

    Args:
        root_tokens: Length-``B`` list of root (last accepted) token IDs.
        candidates_per_req: Per-request list of candidate nodes
            ``(cum_prob, token_id, cand_id, parent_cand_id)``, where
            ``cand_id >= 1``, ``parent_cand_id == 0`` attaches to the root, and
            ``0 <= parent_cand_id < cand_id``.
        m_budget: Maximum total verified tokens across the batch (``>= B``).
        t_max: Maximum tokens per request (including root).
        max_depth: Maximum depth levels (including root).

    Returns:
        A validated CPU ``BatchTreePlan`` with deterministic DFS ordering per
        request and ``is_branched[r]`` marking non-chain requests.
    """
    num_reqs = len(root_tokens)
    if len(candidates_per_req) != num_reqs:
        raise ValueError(
            f"candidates_per_req length ({len(candidates_per_req)}) must match root_tokens length ({num_reqs})"
        )
    if m_budget < num_reqs:
        raise ValueError(f"m_budget={m_budget} < batch size B={num_reqs}")
    if num_reqs == 0:
        return BatchTreePlan(
            draft_tokens=torch.empty((0,), dtype=torch.long),
            parent=torch.empty((0,), dtype=torch.int32),
            query_start_loc=torch.zeros((1,), dtype=torch.int32),
            ancestors=torch.empty((0, max_depth), dtype=torch.int32),
            depth=torch.empty((0,), dtype=torch.int32),
            tree_mask_i8=torch.empty((0, t_max), dtype=torch.int8),
            is_branched=torch.empty((0,), dtype=torch.bool),
        )

    d_budget = m_budget - num_reqs

    # Global priority list: sort by (-cum_prob, req_idx, cand_id) so parents precede children.
    global_cands: list[tuple[float, int, int, int, int]] = []
    for r, cands in enumerate(candidates_per_req):
        seen_cids: set[int] = set()
        for cp, tok_id, cid, pcid in cands:
            if cid < 1:
                raise ValueError(f"request {r} has invalid cand_id {cid}; must be >= 1")
            if cid in seen_cids:
                raise ValueError(f"request {r} has duplicate cand_id {cid}")
            seen_cids.add(cid)
            global_cands.append((cp, r, cid, pcid, tok_id))
    global_cands.sort(key=lambda x: (-x[0], x[1], x[2]))

    selected: list[list[tuple[int, int, int]]] = [[] for _ in range(num_reqs)]
    selected_depth: list[dict[int, int]] = [{0: 0} for _ in range(num_reqs)]
    used = [0] * num_reqs
    picked = 0

    for _cp, r, cid, pcid, tok_id in global_cands:
        if picked >= d_budget:
            break
        if used[r] >= t_max - 1:
            continue
        parent_depth = selected_depth[r].get(pcid)
        if parent_depth is None:
            continue  # enforce strict prefix-closure even on probability ties
        node_depth = parent_depth + 1
        if node_depth >= max_depth:
            continue  # enforce depth < max_depth before validate_tree
        selected[r].append((cid, pcid, tok_id))
        selected_depth[r][cid] = node_depth
        used[r] += 1
        picked += 1

    # Pack each request in deterministic DFS order with request-relative indices 0..q_len-1.
    all_tokens: list[int] = []
    all_parents: list[int] = []
    qsl = [0]
    is_branched: list[bool] = []

    for r in range(num_reqs):
        children: dict[int, list[tuple[int, int]]] = {0: []}
        for cid, pcid, tok_id in selected[r]:
            children.setdefault(pcid, []).append((cid, tok_id))
            children.setdefault(cid, [])
        for k in children:
            children[k].sort(key=lambda x: x[0])

        req_tokens = [root_tokens[r]]
        req_parents = [-1]
        stack: list[tuple[int, int, int]] = []
        for cid, tok_id in reversed(children[0]):
            stack.append((cid, tok_id, 0))
        while stack:
            cid, tok_id, p_local = stack.pop()
            my_local = len(req_tokens)
            req_tokens.append(tok_id)
            req_parents.append(p_local)
            for child_cid, child_tok in reversed(children[cid]):
                stack.append((child_cid, child_tok, my_local))

        branched = any(req_parents[i] != i - 1 for i in range(1, len(req_parents)))
        is_branched.append(branched)
        all_tokens.extend(req_tokens)
        all_parents.extend(req_parents)
        qsl.append(len(all_tokens))

    parent_t = torch.tensor(all_parents, dtype=torch.int32)
    qsl_t = torch.tensor(qsl, dtype=torch.int32)
    validate_tree(parent_t, qsl_t, t_max=t_max, max_depth=max_depth)
    ancestors, depth = ancestor_table(parent_t, qsl_t, max_depth=max_depth)

    total = parent_t.numel()
    mask_i8 = torch.zeros((total, t_max), dtype=torch.int8)
    for t in range(total):
        d = int(depth[t])
        for k in range(d + 1):
            mask_i8[t, int(ancestors[t, k])] = 1

    return BatchTreePlan(
        draft_tokens=torch.tensor(all_tokens, dtype=torch.long),
        parent=parent_t,
        query_start_loc=qsl_t,
        ancestors=ancestors,
        depth=depth,
        tree_mask_i8=mask_i8,
        is_branched=torch.tensor(is_branched, dtype=torch.bool),
    )
