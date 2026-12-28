# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch


@dataclass
class TreeLayout:
    """Flattened draft trees indexed by request slots or batch rows.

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

    @classmethod
    def for_requests(cls, tokens: torch.Tensor) -> "TreeLayout":
        """Keep the token IDs in their vLLM buffer and allocate the topology."""
        rows, budget = tokens.shape
        links = (rows, budget + 1)
        device = tokens.device
        return cls(
            tokens=tokens,
            depths=torch.zeros_like(tokens, dtype=torch.int32),
            parents=torch.full_like(tokens, -1, dtype=torch.int32),
            num_nodes=torch.zeros(rows, dtype=torch.int32, device=device),
            visibility=torch.zeros((rows, budget, budget), dtype=torch.bool, device=device),
            first_child=torch.full(links, -1, dtype=torch.int32, device=device),
            next_sibling=torch.full(links, -1, dtype=torch.int32, device=device),
        )

    def verifiable_draft_node_counts(self, query_start_loc: torch.Tensor, cu_num_logits: torch.Tensor) -> torch.Tensor:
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

    def reset(self, idx: int) -> None:
        """Clear the topology in a reused request slot."""
        self.num_nodes[idx] = 0
        self.depths[idx].zero_()
        self.parents[idx].fill_(-1)
        self.visibility[idx].zero_()
        self.first_child[idx].fill_(-1)
        self.next_sibling[idx].fill_(-1)

    def publish(self, idx_mapping: torch.Tensor, tree: "TreeLayout") -> None:
        """Write proposal topology into request slots."""
        self.depths[idx_mapping] = tree.depths
        self.parents[idx_mapping] = tree.parents
        self.visibility[idx_mapping] = tree.visibility
        self.num_nodes[idx_mapping] = tree.num_nodes
        self.first_child[idx_mapping] = tree.first_child
        self.next_sibling[idx_mapping] = tree.next_sibling

    def gather(self, idx_mapping: torch.Tensor | slice) -> "TreeLayout":
        """Gather reordered requests or view a contiguous prefix of a graph batch."""
        return TreeLayout(
            visibility=self.visibility[idx_mapping],
            num_nodes=self.num_nodes[idx_mapping],
            tokens=self.tokens[idx_mapping],
            depths=self.depths[idx_mapping],
            parents=self.parents[idx_mapping],
            first_child=self.first_child[idx_mapping],
            next_sibling=self.next_sibling[idx_mapping],
        )


@dataclass
class TreeAcceptance:
    """Device-side result shared by verification and accepted-state transport.

    ``path_node_ids`` is [R, K], excludes the root and uses -1 for its unused
    suffix. The other fields are [R]. ``num_sampled`` includes the bonus token
    and ``last_accepted_node_id`` is the last accepted node, or zero for the root.
    An inactive row has zero sampled tokens and uses the root node ID.
    Buffers belong to the verifier and remain valid until its next call.
    """

    path_node_ids: torch.Tensor
    num_sampled: torch.Tensor
    last_accepted_node_id: torch.Tensor
    active: torch.Tensor
