# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate scheduler rows into device ancestry without changing slot ownership."""

import torch

from vllm_ascend.ops.triton.spec_decode.tree.node_pool import build_ancestors

from .mixed_batch import TreeMixedBatch
from .node_pool import select_layout


def stage_tree_batch(batch, pool, shape):
    if not batch.num_draft_tokens:
        return
    geometry = TreeMixedBatch.from_batch(batch, shape.budget)
    n, r = batch.num_tokens, batch.num_reqs
    tree = select_layout(pool, batch.idx_mapping[:r])
    qsl = batch.query_start_loc[: r + 1]
    rows = torch.arange(n, device=qsl.device)
    owners = torch.searchsorted(qsl[1:], rows.int(), right=True).long()
    local = rows - qsl[owners]
    # cu_num_logits includes exactly one bonus per request, including
    # prefill chunks. Never use stale trees on newly reused request slots.
    counts = (batch.cu_num_logits[1 : r + 1] - batch.cu_num_logits[:r] - 1).clamp_min(0)
    linear_lengths = None
    if geometry.mixed:
        linear_lengths = torch.tensor(geometry.linear_lengths, device=qsl.device, dtype=torch.int32)
        counts = torch.where(linear_lengths > 0, 0, counts)
    tree.num_nodes = torch.minimum(tree.num_nodes, counts).int().contiguous()
    ancestors, _, depths, _, parent = build_ancestors(
        tree.parents, tree.depths, tree.num_nodes, owners, qsl, shape.depth
    )
    scheduled = counts[owners] > 0
    token_valid = local <= tree.num_nodes[owners]
    if linear_lengths is not None:
        token_valid = torch.where(scheduled, token_valid, local < linear_lengths[owners])
    original = batch.positions[:n]
    prefix = original[qsl[:-1].long()]
    start = prefix[owners]
    positions = torch.where(scheduled, start + depths, original)
    # No physical siblings can be addressed by a RoPE position. Cache
    # destinations are derived separately, only after verification.
    batch.positions[:n].copy_(positions)
    batch.tree_layout = tree
    batch.tree_plan = dict(
        n=n,
        n_req=r,
        max_q=shape.depth + 1,
        req_cu=geometry.starts,
        mixed=geometry.mixed,
        linear_lengths=linear_lengths,
        req_ids=owners,
        query_start_loc=qsl,
        local=local,
        prefix=prefix,
        start=start,
        depths=depths,
        ancestors=ancestors,
        parent=parent,
        positions=positions,
        tree_rows=scheduled,
        token_valid=token_valid,
        req_valid=scheduled & token_valid & (tree.num_nodes[owners] > 0),
        counts=tree.num_nodes,
        parents=tree.parents,
        width=shape.target_query_len,
        publish=[],
        records=[],
        rings=[],
    )
