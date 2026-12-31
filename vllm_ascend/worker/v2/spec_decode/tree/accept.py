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
"""Greedy acceptance on ragged speculative draft trees.

The root (position ``0``) is always accepted. Any subsequent position ``i > 0``
is accepted iff its parent is accepted and ``draft_tokens[bos + i]`` equals
``target_argmax[bos + parent[bos + i]]``. The accepted path is the root-to-node
path of the deepest accepted position, breaking depth ties in favor of the
earliest DFS position. On plain chains this reduces identically to standard
sequential greedy verification.
"""

import torch

from vllm_ascend.worker.v2.spec_decode.tree.shapes import (
    D_MAX,
    T_MAX,
    ancestor_table,
)


def greedy_accept_tree(
    draft_tokens: torch.Tensor,
    parent: torch.Tensor,
    target_argmax: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    max_depth: int = D_MAX,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference CPU implementation of greedy draft-tree acceptance.

    Returns:
        ``(accepted_pos [B, max_depth] int32 padded with -1, num_accepted [B]
        int32 including root, bonus [B] matching target_argmax.dtype)``.
    """
    qsl = query_start_loc.tolist()
    rows = len(qsl) - 1
    d, p, tgt = draft_tokens.tolist(), parent.tolist(), target_argmax.tolist()
    accepted_pos = torch.full((rows, max_depth), -1, dtype=torch.int32)
    num_accepted = torch.zeros(rows, dtype=torch.int32)
    bonus = torch.zeros(rows, dtype=target_argmax.dtype)
    for r in range(rows):
        bos, eos = qsl[r], qsl[r + 1]
        if eos == bos:
            continue
        paths = {0: [0]}
        best = [0]
        for i in range(1, eos - bos):
            pi = p[bos + i]
            if pi in paths and d[bos + i] == tgt[bos + pi]:
                paths[i] = paths[pi] + [i]
                if len(paths[i]) > len(best):
                    best = paths[i]
        accepted_pos[r, : len(best)] = torch.tensor(best, dtype=torch.int32)
        num_accepted[r] = len(best)
        bonus[r] = tgt[bos + best[-1]]
    return accepted_pos, num_accepted, bonus


def greedy_accept_tree_device(
    draft_tokens: torch.Tensor,
    parent: torch.Tensor,
    target_argmax: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    ancestors: torch.Tensor | None = None,
    depth: torch.Tensor | None = None,
    t_max: int = T_MAX,
    max_depth: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync vectorized greedy tree acceptance (CPU or NPU).

    Matches ``greedy_accept_tree`` bit-for-bit on chains, arbitrary DFS trees,
    ragged batches, and empty requests. Passing precomputed device tensors
    ``ancestors`` (``[T, max_depth]``) and ``depth`` (``[T]``) avoids all host syncs;
    ``max_depth`` is inferred from ``ancestors.shape[1]`` when ``ancestors`` is provided.
    """
    device = draft_tokens.device
    if ancestors is not None:
        if ancestors.ndim != 2:
            raise ValueError(f"ancestors must be 2D [T, max_depth], got shape {tuple(ancestors.shape)}")
        d_max = int(ancestors.shape[1])
        if max_depth is not None and max_depth != d_max:
            raise ValueError(f"max_depth={max_depth} does not match ancestors.shape[1]={d_max}")
    else:
        d_max = D_MAX if max_depth is None else max_depth

    rows = query_start_loc.numel() - 1
    if rows == 0:
        return (
            torch.empty((0, d_max), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=target_argmax.dtype, device=device),
        )
    if ancestors is None or depth is None:
        if device.type != "cpu":
            raise ValueError(
                "ancestors and depth must be provided for non-CPU devices to avoid "
                "host-device synchronization in the hot path."
            )
        ancestors, depth = ancestor_table(parent.cpu(), query_start_loc.cpu(), max_depth=d_max)
        ancestors, depth = ancestors.to(device=device), depth.to(device=device)

    bos = query_start_loc[:-1].to(torch.long)  # [B]
    q_len = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.long)  # [B]
    slots = torch.arange(t_max, device=device, dtype=torch.long)  # [t_max]
    valid = slots[None, :] < q_len[:, None]  # [B, t_max]

    total = draft_tokens.numel()
    if total == 0:
        return (
            torch.full((rows, d_max), -1, dtype=torch.int32, device=device),
            torch.zeros((rows,), dtype=torch.int32, device=device),
            torch.zeros((rows,), dtype=target_argmax.dtype, device=device),
        )

    flat_idx = (bos[:, None] + slots[None, :]).clamp(max=total - 1)  # [B, t_max]
    draft_pad = draft_tokens[flat_idx]  # [B, t_max]
    tgt_pad = target_argmax[flat_idx]  # [B, t_max]
    parent_pad = parent[flat_idx].to(torch.long).clamp(min=0, max=t_max - 1)  # [B, t_max]
    ancestors_pad = ancestors[flat_idx]  # [B, t_max, d_max]
    depth_pad = depth[flat_idx].to(torch.long)  # [B, t_max]

    tgt_at_parent = tgt_pad.gather(1, parent_pad)  # [B, t_max]
    is_root = slots[None, :] == 0
    edge_ok = valid & (is_root | (draft_pad == tgt_at_parent))  # [B, t_max]

    # A node is accepted iff every ancestor along its root-to-node path is valid.
    ancestors_clamped = ancestors_pad.clamp(min=0, max=t_max - 1).to(torch.long)
    path_ok = edge_ok.gather(1, ancestors_clamped.view(rows, t_max * d_max)).view(rows, t_max, d_max)
    node_accepted = valid & (path_ok | (ancestors_pad < 0)).all(dim=-1)  # [B, t_max]

    # Maximize depth, breaking ties by earliest DFS index.
    score = torch.where(
        node_accepted,
        (depth_pad + 1) * t_max + (t_max - 1 - slots[None, :]),
        torch.full_like(depth_pad, -1),
    )
    best_node = score.argmax(dim=-1)  # [B]
    has_any = node_accepted.any(dim=-1)  # [B]

    best_depth = depth_pad.gather(1, best_node[:, None]).squeeze(1)
    num_accepted = torch.where(
        has_any,
        (best_depth + 1).to(torch.int32),
        torch.zeros(rows, dtype=torch.int32, device=device),
    )

    best_ancestors = ancestors_pad.gather(1, best_node[:, None, None].expand(rows, 1, d_max)).squeeze(1)
    accepted_pos = torch.where(has_any[:, None], best_ancestors, torch.full_like(best_ancestors, -1))

    best_bonus = tgt_pad.gather(1, best_node[:, None]).squeeze(1)
    bonus = torch.where(has_any, best_bonus, torch.zeros_like(best_bonus))
    return accepted_pos, num_accepted, bonus
