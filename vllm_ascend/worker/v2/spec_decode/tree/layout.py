# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

import torch


@dataclass
class TreeLayout:
    """Flattened draft tree for a batch of parallel-draft logits.

    Naming:
        node_id: vertex id including root (root=0, draft nodes 1..N).
        slot: non-root layout index ``0..budget-1`` for node ``slot+1``.
        parent_id: parent ``node_id`` of a non-root node.
        num_nodes: number of valid non-root nodes.
        spec_num: draft depth dimension of ``draft_logits``.

    Slot-indexed (non-root): tokens, depths, parents, visibility, num_nodes.
    Node-id-indexed (includes root 0): values in parents, first_child,
    and next_sibling.

    Attributes:
        tokens: [R, budget] token id of non-root node i+1.
        depths: [R, budget] depth of non-root node i+1 (from 1).
        parents: [R, budget] parent node id of non-root node i+1.
        num_nodes: [R] number of valid non-root nodes.
        visibility: [R, budget, budget] whether non-root node i+1 can see
            non-root node j+1 (seeing root is implicit).
        first_child: [R, budget+1] first child node id of node p; -1 if none.
        next_sibling: [R, budget+1] next sibling node id of node c; -1 if none.
    """

    tokens: torch.Tensor
    depths: torch.Tensor
    parents: torch.Tensor
    num_nodes: torch.Tensor
    visibility: torch.Tensor
    first_child: torch.Tensor
    next_sibling: torch.Tensor

    def verified_node_counts(self, query_start_loc: torch.Tensor, cu_num_logits: torch.Tensor) -> torch.Tensor:
        """Bound each tree by its actual target query and logit rows on device.

        Root occupies row zero in both intervals. A truncated verification
        therefore exposes only a topological prefix of the stored draft tree.
        The links remain unchanged; traversal skips children outside this bound.
        """
        num_reqs = self.tokens.shape[0]
        query_counts = query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
        logit_counts = cu_num_logits[1 : num_reqs + 1] - cu_num_logits[:num_reqs]
        counts = torch.minimum(self.num_nodes, torch.minimum(query_counts, logit_counts) - 1)
        return counts.clamp(min=0, max=self.tokens.shape[1]).to(torch.int32)


# Reused scatter source for finalize_tree_layout ([max_reqs, 1]).
_scatter_node_id_buf: torch.Tensor | None = None


def ensure_finalize_scratch(num_reqs: int, device: torch.device) -> None:
    """Pre-size the finalize scatter buffer so ACLGraph capture does not grow it."""
    global _scatter_node_id_buf
    if (
        _scatter_node_id_buf is None
        or _scatter_node_id_buf.shape[0] < num_reqs
        or _scatter_node_id_buf.device != device
    ):
        _scatter_node_id_buf = torch.empty((num_reqs, 1), dtype=torch.int32, device=device)


def finalize_tree_layout(
    out: TreeLayout,
    tokens: torch.Tensor,
    depths: torch.Tensor,
    parent_ids: torch.Tensor,
    num_nodes: int,
    force_torch: bool = False,
) -> TreeLayout:
    """Write selected nodes into ``out`` and fill sibling links + visibility.

    Args:
        out: destination layout (cleared then filled).
        tokens: [R, num_nodes] token ids of kept non-root nodes.
        depths: [R, num_nodes] depths (from 1).
        parent_ids: [R, num_nodes] parent node ids (0 = root).
        num_nodes: number of non-root nodes (same for every request in the batch).
        force_torch: skip Triton and use the reference implementation.
    """
    if not force_torch and tokens.device.type == "npu":
        return _finalize_tree_layout_triton(out, tokens, depths, parent_ids, num_nodes)
    return finalize_tree_layout_torch(out, tokens, depths, parent_ids, num_nodes)


def _finalize_tree_layout_triton(
    out: TreeLayout,
    tokens: torch.Tensor,
    depths: torch.Tensor,
    parent_ids: torch.Tensor,
    num_nodes: int,
) -> TreeLayout:
    out.tokens.fill_(-1)
    out.depths.zero_()
    out.parents.fill_(-1)
    out.tokens[:, :num_nodes] = tokens.to(out.tokens.dtype)
    out.depths[:, :num_nodes] = depths.to(out.depths.dtype)
    out.parents[:, :num_nodes] = parent_ids.to(out.parents.dtype)
    out.num_nodes[:] = num_nodes
    _finalize_tree_layout_links_triton(out, num_nodes)
    return out


def _finalize_tree_layout_links_triton(out: TreeLayout, num_nodes: int) -> None:
    from vllm_ascend.ops.triton.spec_decode.tree.finalize_layout import (
        finalize_tree_layout_triton,
    )

    finalize_tree_layout_triton(
        out.parents,
        out.first_child,
        out.next_sibling,
        out.visibility,
        num_nodes,
    )


def finalize_tree_layout_from_state(
    out: TreeLayout,
    priority: torch.Tensor,
    state_tokens: torch.Tensor,
    state_depths: torch.Tensor,
    state_parents: torch.Tensor,
    num_nodes: int,
    force_torch: bool = False,
) -> TreeLayout:
    """Prune a builder pool and finalize links with one NPU-side path.

    FULL graph capture uses this entry point so budget selection does not
    create Torch argsort/sort/gather/scatter intermediates.  The Torch path
    remains available for CPU tests and explicit fallback callers.
    """
    if not force_torch and priority.device.type == "npu":
        if (
            1 <= out.tokens.shape[1] <= 63
            and priority.shape[1] <= 256
            and 0 <= num_nodes <= min(priority.shape[1], out.tokens.shape[1])
        ):
            from vllm_ascend.ops.triton.spec_decode.tree.fused_layout import (
                prune_and_finalize_tree_layout_triton,
            )

            prune_and_finalize_tree_layout_triton(
                priority,
                state_tokens,
                state_depths,
                state_parents,
                out.tokens,
                out.depths,
                out.parents,
                out.first_child,
                out.next_sibling,
                out.visibility,
                num_nodes,
            )
            out.num_nodes[:] = num_nodes
            return out

        from vllm_ascend.ops.triton.spec_decode.tree.prune_layout import (
            prune_tree_layout_triton,
        )

        prune_tree_layout_triton(
            priority,
            state_tokens,
            state_depths,
            state_parents,
            out.tokens,
            out.depths,
            out.parents,
            num_nodes,
        )
        out.num_nodes[:] = num_nodes
        _finalize_tree_layout_links_triton(out, num_nodes)
        return out

    kept = priority.argsort(dim=-1, descending=True, stable=True)[:, :num_nodes]
    kept_ids = (kept + 1).sort(dim=-1).values
    old_to_new = torch.zeros((priority.shape[0], priority.shape[1] + 1), dtype=torch.long, device=priority.device)
    new_ids = torch.arange(1, num_nodes + 1, device=priority.device, dtype=torch.long)
    old_to_new.scatter_(1, kept_ids, new_ids.unsqueeze(0).expand(priority.shape[0], -1))
    parent_ids = old_to_new.gather(1, state_parents.gather(1, kept_ids))
    return finalize_tree_layout(
        out,
        state_tokens.gather(1, kept_ids - 1),
        state_depths.gather(1, kept_ids - 1),
        parent_ids,
        num_nodes,
        force_torch=True,
    )


def finalize_tree_layout_torch(
    out: TreeLayout,
    tokens: torch.Tensor,
    depths: torch.Tensor,
    parent_ids: torch.Tensor,
    num_nodes: int,
) -> TreeLayout:
    global _scatter_node_id_buf
    num_reqs = tokens.shape[0]
    device = tokens.device

    out.tokens.fill_(-1)
    out.depths.zero_()
    out.parents.fill_(-1)
    out.visibility.zero_()
    out.first_child.fill_(-1)
    out.next_sibling.fill_(-1)

    out.tokens[:, :num_nodes] = tokens.to(out.tokens.dtype)
    out.depths[:, :num_nodes] = depths.to(out.depths.dtype)
    out.parents[:, :num_nodes] = parent_ids.to(out.parents.dtype)
    out.num_nodes[:] = num_nodes

    if (
        _scatter_node_id_buf is None
        or _scatter_node_id_buf.shape[0] < num_reqs
        or _scatter_node_id_buf.device != device
    ):
        _scatter_node_id_buf = torch.empty((num_reqs, 1), dtype=torch.int32, device=device)
    node_id_buf = _scatter_node_id_buf[:num_reqs]

    for slot in range(num_nodes):
        node_id = slot + 1
        parent_id = parent_ids[:, slot]
        cur_first = torch.gather(out.first_child[:, : num_nodes + 1], 1, parent_id.unsqueeze(1)).squeeze(1)
        out.next_sibling[:, node_id] = cur_first
        node_id_buf.fill_(node_id)
        out.first_child.scatter_(1, parent_id.unsqueeze(1), node_id_buf)

    for slot in range(num_nodes):
        parent_id = parent_ids[:, slot]
        if slot > 0:
            src_idx = (parent_id - 1).clamp(min=0)
            parent_vis = torch.gather(
                out.visibility[:, :num_nodes, :slot],
                1,
                src_idx.unsqueeze(1).unsqueeze(-1).expand(-1, 1, slot),
            ).squeeze(1)
            out.visibility[:, slot, :slot] = torch.where(
                (parent_id > 0).unsqueeze(-1),
                parent_vis,
                out.visibility[:, slot, :slot],
            )
        out.visibility[:, slot, slot] = True
    return out
