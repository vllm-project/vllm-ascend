# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Branch-local token history for Qwen4's PLE n-gram embeddings.

A flattened tree is not a causal token sequence: the previous physical row
can belong to a sibling. PLE therefore needs each node's ancestor history,
including the committed prefix when that history crosses the tree root.
"""

import torch


def fill_tree_ngram_context(
    node_tokens: torch.Tensor,
    parents: torch.Tensor,
    prefix_context: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Write the tokens preceding each node, oldest first, into ``out``.

    ``node_tokens`` and ``parents`` have shape ``[requests, nodes]`` and include
    the verified anchor as node zero. ``parents[:, 0]`` is -1; every other
    parent must refer to an earlier node in the same request. The common tree
    validator owns topology validation before these tensors reach the worker.
    ``prefix_context`` contains the committed tokens immediately before the
    anchor and has shape ``[requests, history]``. The caller preallocates
    ``out`` with shape ``[requests, nodes, history]``.

    Traversal is bounded by the n-gram context length, not tree depth. It uses
    no device-to-host reads and preserves the caller's output allocation.
    """
    if node_tokens.ndim != 2 or parents.shape != node_tokens.shape:
        raise ValueError("node tokens and parents must have matching two-dimensional shapes")
    if prefix_context.ndim != 2 or prefix_context.shape[0] != node_tokens.shape[0]:
        raise ValueError("prefix context must have one row per request")
    history = prefix_context.shape[1]
    if out.shape != (*node_tokens.shape, history):
        raise ValueError("output must have shape [requests, nodes, history]")
    if node_tokens.dtype not in (torch.int32, torch.int64) or parents.dtype not in (torch.int32, torch.int64):
        raise ValueError("node tokens and parent indices must be integer tensors")
    if prefix_context.dtype != node_tokens.dtype or out.dtype != node_tokens.dtype:
        raise ValueError("prefix context and output must preserve the token dtype")
    if any(t.device != node_tokens.device for t in (parents, prefix_context, out)):
        raise ValueError("tree token history tensors must be on the same device")
    if history == 0 or node_tokens.numel() == 0:
        return

    ancestor = parents.to(torch.int64)
    for distance in range(1, history + 1):
        in_tree = ancestor >= 0
        tree_indices = ancestor.clamp_min(0)
        tree_tokens = node_tokens.gather(1, tree_indices)
        # -1 means the last prefix token; -2 means the previous token, etc.
        # Clamp the unused prefix indices of in-tree rows before gather.
        prefix_indices = (history + ancestor).clamp(min=0, max=history - 1)
        prefix_tokens = prefix_context.gather(1, prefix_indices)
        out[:, :, history - distance].copy_(torch.where(in_tree, tree_tokens, prefix_tokens))
        ancestor = torch.where(in_tree, parents.gather(1, tree_indices), ancestor - 1)
