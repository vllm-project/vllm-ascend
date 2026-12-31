# SPDX-License-Identifier: Apache-2.0
"""Opt-in GDN tree-to-chain APC copies, independent of model integration.

The tree owner supplies private, distinct destination pages and in-range IDs.
Repeated source nodes are supported; repeated destinations are OUTSIDE the
contract because parallel scatter cannot define their write ordering. These
are device-value/ownership contracts, not metadata eligibility checks; callers
must establish them without adding host synchronization to every copy.

All source snapshots complete before destination writes. Defaults retain the
Torch reference path. This module does not enable a user config or integrate
any model: the Qwen4 tree-state caller is delivered separately by PR #29384.
"""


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


def linearize_gdn_tree_request(conv, temporal, pages, path, width, dim_first, *, use_strided_page_copy=False):
    """Complete single-request transaction, including the outer conv page.

    ``pages``/``path`` are the nonempty scheduled request slices. The first
    page owns convolution history, and temporal destinations must be distinct.
    Eligibility is checked before the first write, independently for conv and
    temporal. Unsupported metadata retains the complete reference path.
    This is the existing tree-state caller's gather/helper/scatter sequence;
    it introduces no device computation or new state-commit convention.
    """
    if type(use_strided_page_copy) is not bool:
        raise ValueError("use_strided_page_copy must be bool")
    if pages.ndim != 1 or path.ndim != 1 or not path.numel() or pages.numel() != path.numel():
        raise ValueError("Single GDN request requires matching nonempty page/path vectors")
    index = pages[:1].long()
    strided_conv = use_strided_page_copy
    if strided_conv:
        from vllm_ascend.ops.triton.strided_page_copy import (
            can_copy_strided_pages,
            gather_strided_pages,
            scatter_strided_pages,
        )

        strided_conv = can_copy_strided_pages(conv, index)
    page = gather_strided_pages(conv, index) if strided_conv else conv.index_select(0, index)
    canonical = page[0].transpose(0, 1) if dim_first else page[0]
    linearize_gdn_tree_state(
        canonical,
        temporal,
        pages,
        path,
        width,
        use_strided_page_copy=use_strided_page_copy,
    )
    if strided_conv:
        scatter_strided_pages(conv, index, page)
    else:
        conv.index_copy_(0, index, page)
