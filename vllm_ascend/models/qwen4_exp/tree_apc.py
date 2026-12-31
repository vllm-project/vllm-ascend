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


def linearize_gdn_tree_state(conv_page, temporal, pages, path, width, *, use_strided_page_copy=False):
    """Reorder a single request's tree pages to ordinary chain coordinates.

    ``conv_page`` is a canonical [history+nodes, channels] view. Temporal
    source pages must be gathered before writing because destination pages
    may alias another node's source. Only path entries up to acceptance are
    subsequently observed by APC; unused path entries are clamped safely.
    The experimental page-copy option defaults off and retains convolution
    processing; unsupported cache metadata uses the original operations.
    """
    if type(use_strided_page_copy) is not bool:
        raise ValueError("use_strided_page_copy must be bool")
    count = path.numel()
    nodes = path.long().clamp(0, count - 1)
    columns = width - 2 + nodes
    activations = conv_page.index_select(0, columns).clone()
    selected_pages = pages[:count].index_select(0, nodes).long()
    if use_strided_page_copy:
        from vllm_ascend.ops.triton.strided_page_copy import (
            can_copy_strided_pages,
            gather_strided_pages,
            scatter_strided_pages,
        )

        use_strided_page_copy = can_copy_strided_pages(temporal, selected_pages) and can_copy_strided_pages(
            temporal, pages[:count].long()
        )
    recurrent = (
        gather_strided_pages(temporal, selected_pages)
        if use_strided_page_copy
        else temporal.index_select(0, selected_pages).clone()
    )
    conv_page[width - 2 : width - 2 + count].copy_(activations)
    if use_strided_page_copy:
        scatter_strided_pages(temporal, pages[:count].long(), recurrent)
    else:
        temporal.index_copy_(0, pages[:count].long(), recurrent)


def linearize_gdn_tree_batch(conv, temporal, pages, path, width, dim_first, *, use_strided_page_copy=False):
    """Linearize equal-width requests, gathering all sources before writes.

    Active speculative pages must be privately writable, as required by the
    parallel tree recurrent kernel itself. The caller bounds the group size
    because the recurrent gather is a complete copy of the selected states.
    No device values are read back to the host.
    The experimental option defaults off; when enabled, it replaces only page
    gather/scatter, leaving path selection and compact convolution work intact.
    """
    if type(use_strided_page_copy) is not bool:
        raise ValueError("use_strided_page_copy must be bool")
    if pages.ndim != 2 or path.shape != pages.shape or pages.shape[1] == 0:
        raise ValueError("GDN batch requires matching nonempty [requests, nodes] tables")
    if pages.shape[0] == 0:
        return
    roots = pages[:, 0].long()
    destinations = pages.reshape(-1).long()
    if use_strided_page_copy:
        from vllm_ascend.ops.triton.strided_page_copy import (
            can_copy_strided_pages,
            gather_strided_pages,
            scatter_strided_pages,
        )

        # Keep the entire transaction on the reference path if either cache
        # layout is unsupported; no cache has been modified at this point.
        use_strided_page_copy = can_copy_strided_pages(conv, roots) and can_copy_strided_pages(temporal, destinations)
    cached = gather_strided_pages(conv, roots) if use_strided_page_copy else conv.index_select(0, roots)
    canonical = cached.transpose(1, 2) if dim_first else cached
    count = pages.shape[1]
    nodes = path.long().clamp(0, count - 1)
    columns = width - 2 + nodes
    activations = canonical.gather(1, columns.unsqueeze(-1).expand(-1, -1, canonical.shape[-1]))
    selected = pages.gather(1, nodes).reshape(-1).long()
    recurrent = (
        gather_strided_pages(temporal, selected) if use_strided_page_copy else temporal.index_select(0, selected)
    )
    canonical[:, width - 2 : width - 2 + count].copy_(activations)
    if use_strided_page_copy:
        scatter_strided_pages(conv, roots, cached)
        scatter_strided_pages(temporal, destinations, recurrent)
    else:
        conv.index_copy_(0, roots, cached)
        temporal.index_copy_(0, destinations, recurrent)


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


def gdn_identity_prefix_rows(counts_host, packed_host):
    """Classify actual APC-visible prefixes from one batched host transfer."""
    result = []
    for count, packed in zip(counts_host, packed_host):
        accepted, path = int(packed[0]), packed[1:]
        if not 0 <= accepted <= count + 1:
            raise ValueError("GDN APC accepted count exceeds actual query width")
        # APC clamps count0 to root. Padding -1 also selects root in the
        # reference, but arbitrary nonroot padding cannot be skipped safely.
        observed = max(accepted, 1)
        nodes = [int(node) for node in path[:observed]]
        if accepted == 0:
            nodes = [max(0, min(node, count)) for node in nodes]
        result.append(count > 0 and nodes == list(range(observed)))
    return tuple(result)


def validate_gdn_canonical_skip(conv, temporal, pages, path, width, dim_first, accepted):
    """Compare logical APC-visible state against the real reorder on clones.

    Native APC shifts conv by max(num_sampled, 1)-1 and picks that temporal
    page. Its copied future conv padding is not a logical input: the next
    tree convolution overwrites node activations and reads only ancestor
    paths. Compare every accepted temporal page and the committed conv window,
    without treating discarded future padding as part of the equality oracle.
    """
    index = pages[:1].long()
    cached = conv.index_select(0, index)
    before = cached[0].transpose(0, 1) if dim_first else cached[0]
    reference = before.clone()
    states = temporal.index_select(0, pages.long())
    expected = states.clone()
    linearize_gdn_tree_state(reference, expected, torch.arange(pages.numel(), device=pages.device), path, width)
    observed = max(accepted, 1)
    offset = observed - 1
    from .tree_qsa_chain import _first_difference

    difference = _first_difference(
        before[offset : offset + width - 1], reference[offset : offset + width - 1], exact=True
    )
    if difference is None:
        difference = _first_difference(states[:observed], expected[:observed], exact=True)
    result = {
        "status": "passed" if difference is None else "mismatch",
        "phase": "apc_accepted_visible_state",
        "accepted_count": accepted,
        "apc_observed_count": observed,
        "future_padding_equal": "not required",
        "first_difference": difference,
    }
    if difference is not None:
        raise RuntimeError("Canonical GDN APC visible state mismatch: " + str(result))
    return result
