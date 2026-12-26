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
    width = shape.target_query_len
    mixed = geometry.mixed
    if not mixed and n == r * width and all(count + 1 == width for count in geometry.drafts):
        # Runner-local, read-only indices. Never cache slot mappings or validity.
        cache = getattr(pool, "_uniform_indices", None)
        if cache is None:
            cache = pool._uniform_indices = {}
        key = (qsl.device, r, width)
        if key not in cache:
            rows = torch.arange(n, device=qsl.device)
            cache[key] = rows, rows // width, rows % width
        rows, owners, local = cache[key]
    else:
        rows = torch.arange(n, device=qsl.device)
        owners = torch.searchsorted(qsl[1:], rows.int(), right=True).long()
        local = rows - qsl[owners]
    # cu_num_logits includes exactly one bonus per request, including
    # prefill chunks. Never use stale trees on newly reused request slots.
    cu = batch.cu_num_logits[: r + 1]
    counts = tree.verified_node_counts(qsl, cu)
    # Rows scheduled as tree placeholders remain distinct from linear
    # prompts even when the stored proposal was invalidated.
    tree_requests = (cu[1:] - cu[:-1]) > 1
    linear_lengths = None
    if mixed:
        linear_lengths = torch.tensor(geometry.linear_lengths, device=qsl.device, dtype=torch.int32)
        tree_requests = tree_requests & (linear_lengths == 0)
        counts = torch.where(tree_requests, counts, 0)
    tree.num_nodes = counts.contiguous()
    ancestors, _, depths, _, parent = build_ancestors(
        tree.parents, tree.depths, tree.num_nodes, owners, qsl, shape.depth
    )
    scheduled = tree_requests[owners]
    token_valid = local <= tree.num_nodes[owners]
    if linear_lengths is not None:
        token_valid = torch.where(scheduled, token_valid, local < linear_lengths[owners])
    original = batch.positions[:n]
    prefix = original[qsl[:-1].long()]
    start = prefix[owners]
    # The ancestry kernel reads each node's stored depth directly. Undo
    # the linear sibling offset before the runner refreshes RoPE.
    positions = torch.where(scheduled, original + depths - local, original)
    # No physical siblings can be addressed by a RoPE position. Cache
    # destinations are derived separately, only after verification.
    batch.positions[:n].copy_(positions)
    batch.tree_layout = tree
    batch.tree_plan = dict(
        n=n,
        n_req=r,
        max_q=shape.depth + 1,
        req_cu=geometry.starts,
        mixed=mixed,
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
        width=width,
        publish=[],
        records=[],
        rings=[],
    )
