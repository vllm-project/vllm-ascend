# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather only accepted hidden rows into the drafter context."""

import torch

from vllm_ascend.ops.triton.spec_decode.tree.fused_compact_query import CompactQueryWorkspace, fused_compact_tree_query_


def unique_context(hidden, aux):
    # Aux layers can expose aliases of the last hidden state.
    return list({x.data_ptr(): x for x in (hidden, *(aux or ())) if x is not None}.values())


def compact_context(batch, hidden, aux, *, workspace=None, stats=None):
    acceptance = getattr(batch, "tree_acceptance", None)
    if acceptance is None:
        return
    values = unique_context(hidden, aux)
    target = getattr(batch, "tree_graph", None)
    if target is not None:
        try:
            replayed = target.query.replay(values, batch.positions)
        except RuntimeError:
            if stats is not None:
                stats.record_lookup("query", hit=False)
            raise
        if stats is not None:
            stats.record_lookup("query", hit=replayed)
            if replayed:
                stats.record_replay("query")
            else:
                stats.record_fallback("query")
        if replayed:
            return
    # A successful graph replay already consumed the post-commit mask.
    path = acceptance.path_node_ids
    active = acceptance.active & (batch.tree_layout.num_nodes > 0)
    starts = batch.query_start_loc[: batch.num_reqs + 1]
    if workspace is None:
        workspace = CompactQueryWorkspace.allocate(path.shape[0], path.shape[1] + 1, path.device)
    elif workspace.src.shape[0] != path.shape[0]:
        workspace = CompactQueryWorkspace(workspace.src[: batch.num_reqs], workspace.dst[: batch.num_reqs])
    if fused_compact_tree_query_(
        tensors=values,
        path_node_ids=path,
        query_start_loc=starts,
        active=active,
        linearize_positions=batch.positions,
        workspace=workspace,
    ):
        return
    plan = batch.tree_plan
    owner, local = plan["req_ids"], plan["local"]
    node = path[owner, (local - 1).clamp(0, path.shape[1] - 1)]
    move = active[owner] & (local > 0) & (local <= acceptance.num_accepted[owner])
    rows = torch.arange(batch.num_tokens, device=path.device)
    src = torch.where(move, starts[owner] + node, rows)
    for x in (*values, batch.positions):
        x[: batch.num_tokens].copy_(x.index_select(0, src))
