# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Canonical speculative layouts consumed by the upstream Mamba APC copier."""

import torch


def ple_prefix_window(state, history, accepted):
    """Read the logical committed window from an expanded speculative page."""
    columns = accepted.long()[:, None] - 1 + torch.arange(history, device=state.device)
    return state.gather(1, columns.unsqueeze(-1).expand(-1, -1, state.shape[-1]))


def ple_linear_timeline(inputs, prefix, path):
    """Stock PLE layout: after root, followed by each proposed path input.

    Offset ``accepted-1`` selects the committed window. Later entries may be
    unused, but no rejected entry occurs before the accepted-window end.
    """
    nodes = path.long().clamp(0, inputs.shape[1] - 1)
    causal = inputs.gather(1, nodes.unsqueeze(-1).expand_as(inputs))
    return torch.cat((prefix[:, 1:], causal), dim=1)


def linearize_gdn_tree_state(conv_page, temporal, pages, path, width):
    """Reorder a single request's tree pages to ordinary chain coordinates.

    ``conv_page`` is a canonical [history+nodes, channels] view. Temporal
    source pages must be gathered before writing because destination pages
    may alias another node's source. Only path entries up to acceptance are
    subsequently observed by APC; unused path entries are clamped safely.
    """
    count = path.numel()
    nodes = path.long().clamp(0, count - 1)
    columns = width - 2 + nodes
    activations = conv_page.index_select(0, columns).clone()
    selected_pages = pages[:count].index_select(0, nodes).long()
    recurrent = temporal.index_select(0, selected_pages).clone()
    conv_page[width - 2 : width - 2 + count].copy_(activations)
    temporal.index_copy_(0, pages[:count].long(), recurrent)


def gather_tree_accepted(accepted_by_request, idx_mapping, counts_host):
    """Map persistent request slots to batch order, then stable spec order.

    PLE/GDN builders classify every count >= 0 as speculative, including
    root-only rows. Their spec row order is the original batch order, while
    ordinary decode/prefill may be reordered separately.
    """
    count = len(counts_host)
    if accepted_by_request.ndim != 1 or idx_mapping.ndim != 1 or idx_mapping.numel() < count:
        raise ValueError("accepted counts require a request-slot vector and complete batch mapping")
    if accepted_by_request.device != idx_mapping.device:
        raise ValueError("accepted counts and request mapping must share a device")
    if idx_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError("request-slot mapping must be an integer tensor")
    if any(c < -1 for c in counts_host):
        raise ValueError("tree counts must use -1 for ordinary requests")
    batch = accepted_by_request.index_select(0, idx_mapping[:count].long())
    rows = torch.tensor([row for row, c in enumerate(counts_host) if c >= 0], device=batch.device, dtype=torch.long)
    return batch, batch.index_select(0, rows)
