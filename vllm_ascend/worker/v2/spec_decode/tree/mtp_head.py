# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Terminal-fork proposals using logits from an existing autoregressive MTP head."""

import torch


def terminal_tree_topology(depth: int, budget: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Keep a causal spine and attach the extra leaves to its last parent.

    Unlike DFlash2's lattice, every probability used here belongs to a parent
    that the autoregressive draft actually evaluated. The extra leaves have no
    descendants, so no off-spine hidden state or transition score is invented.
    """
    if depth < 1 or budget < depth:
        raise ValueError("MTP terminal trees require 1 <= depth <= budget")
    parents = (-1, *range(depth), *((depth - 1,) * (budget - depth)))
    depths = (*range(depth + 1), *((depth,) * (budget - depth)))
    return parents, depths


def fill_terminal_candidates(logits: torch.Tensor, greedy_tokens: torch.Tensor, out: torch.Tensor) -> None:
    """Keep the existing greedy decision first and add distinct high-logit leaves."""
    if logits.ndim != 2 or out.ndim != 2 or greedy_tokens.shape != (logits.shape[0],):
        raise ValueError("terminal selection expects [requests, vocab] logits and one greedy token per request")
    if out.shape[0] != logits.shape[0] or not 1 <= out.shape[1] <= logits.shape[1]:
        raise ValueError("terminal candidate width must fit the vocabulary")
    out[:, 0].copy_(greedy_tokens)
    if out.shape[1] == 1:
        return
    # Preserve upstream's tie-breaking for the spine. topk alone can omit the
    # chosen greedy id when several logits tie at the selection boundary.
    alternatives = logits.scatter(1, greedy_tokens.long().unsqueeze(1), -float("inf"))
    out[:, 1:].copy_(alternatives.topk(out.shape[1] - 1, dim=-1).indices)


def pack_terminal_tree(chain: torch.Tensor, terminals: torch.Tensor, out: torch.Tensor) -> None:
    """Flatten a spine and its final siblings in parent-before-child order."""
    if chain.ndim != 2 or terminals.ndim != 2 or chain.shape[0] != terminals.shape[0]:
        raise ValueError("chain and terminal proposals must have matching request dimensions")
    depth = chain.shape[1]
    if depth < 1 or terminals.shape[1] < 1 or out.shape != (chain.shape[0], depth + terminals.shape[1] - 1):
        raise ValueError("output width must equal spine depth plus extra terminal leaves")
    out[:, : depth - 1].copy_(chain[:, : depth - 1])
    out[:, depth - 1 :].copy_(terminals)


def compact_mtp_target_rows(batch, path: torch.Tensor, hidden: torch.Tensor, aux: list[torch.Tensor] | None) -> None:
    """Present an accepted target path as causal teacher-forcing input to MTP.

    DFlash consumes target hidden states, whereas MTP also shifts target token
    ids by one. Compact both before its existing prefill routine sees them.
    Keep the physical padded row count and query boundaries unchanged: the
    standard proposer already masks its rejected tail using ``num_rejected``.
    """
    if batch.positions.ndim != 1:
        raise ValueError("MTP tree compaction expects the runner's scalar token positions")
    if batch.num_tokens == 0:
        return
    offsets = torch.arange(batch.num_tokens, device=path.device)
    starts = batch.query_start_loc[: batch.num_reqs + 1]
    requests = torch.bucketize(offsets, starts[1:].long(), right=True)
    depth = offsets - starts[requests]
    node = path[requests, depth.clamp_max(path.shape[1] - 1)]
    source = torch.where((depth < path.shape[1]) & (node >= 0), starts[requests] + node, offsets)
    # Read every root before overwriting positions. Siblings have equal logical
    # positions during target verification, but rejected MTP rows remain causal
    # padding in the linear draft attention metadata.
    linear_positions = batch.positions[starts[requests].long()] + depth
    for tensor in (batch.input_ids, hidden, *(aux or [])):
        tensor[: batch.num_tokens].copy_(tensor.index_select(0, source))
    batch.positions[: batch.num_tokens].copy_(linear_positions)
