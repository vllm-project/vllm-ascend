# SPDX-License-Identifier: Apache-2.0
"""GDN state rollback for draft-tree speculative decoding.

``tree_spec_config`` verifies a draft *tree*: the target model runs
``1 + budget`` tokens per request (the already-accepted root plus ``budget``
non-root nodes) and acceptance walks one root-to-leaf path through them. GDN
caches one recurrent state per page, so the state layout has to follow the tree
instead of the linear MTP chain:

* state slot ``j`` (0-based) holds the recurrent state *after* tree node ``j``;
  slot 0 is the root, whose state is the committed prefix state, and slot
  ordering matches node id ordering (every builder guarantees
  ``parent_id < node_id``);
* node ``j`` starts from its parent's slot, so dropping the rejected siblings is
  a pure index change -- no state copy and no recomputation;
* after sampling, the next step resumes from the verifier's accepted endpoint.
  The model state converts this zero-based node ID into a one-based state cursor.

The number of slots (``1 + budget``) is the target width used by
:func:`widen_mamba_spec_for_tree` and by ``AscendGDNAttentionMetadataBuilder``
when sizing its verification buffers.

Only the Qwen GDN path (``MambaAttentionBackendEnum.GDN_ATTN``) is wired up so
far; :func:`validate_tree_state_slots` rejects a draft tree on any other state
backend (KDA, Mamba1/2, short-conv, pure linear attention) instead of silently
serving stale states.

The kernel side is tree-agnostic: :func:`compute_tree_init_state_indices` turns
the ``[R, slots]`` page table plus the tree's parent ids into a per-token table
of *page ids to load the initial state from*, which the recurrent op consumes
through its ``init_state_indices`` input. Node ``t`` therefore loads
its parent's page and writes its own, both indexed by the same slot table.
"""

import math
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.utils.torch_utils import get_dtype_size

from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.model_executor.layers.mamba.mamba_utils import ConvComponentSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_pages import GDNTreePageBatch

# Keep the existing graph layouts: direct verification for small trees and
# fixed-width indexed verification for wider trees.
GDN_TREE_DIRECT_VERIFY_MAX_SLOTS = 16
_TREE_KERNEL_BLOCK_SIZE = 128

# State blocks per request on the RecoverSSM path: verify reads the root
# page and commit writes the accepted-path page, so a small ring suffices
# (the third keeps the conv page out of the rotation); the baseline keeps
# one block per node.
RECOVERSSM_STATE_RING_BLOCKS = 3


def tree_state_slot_count(vllm_config) -> int | None:
    """Number of GDN state slots needed per request.

    Returns ``None`` when no draft tree is active, i.e. the caller must keep the
    linear-chain layout. Tree verification stores one recurrent snapshot per
    node, so its page table has one root slot plus the non-root node budget.
    """
    from vllm_ascend.attention.tree_attention.common_tree import TreeShape

    shape = TreeShape.from_config(vllm_config)
    if shape is None:
        return None
    if get_mamba_cache_mode(vllm_config.cache_config) == "align":
        # The align pre-copy kernel migrates the running state page and shifts
        # its short-conv window by ``num_accepted_tokens - 1``. A draft tree
        # cannot express that: the cursor is a node id and a node's window is
        # its own root-to-node chain instead of the previous batch entry, so the
        # shifted window would silently corrupt the conv history. The recurrent
        # state does not care: every node keeps its own page.
        raise NotImplementedError(
            "tree_spec_config is not supported with mamba_cache_mode='align' "
            "yet; the align pre-copy shift of the short-conv state has no "
            "draft-tree equivalent. Disable prefix caching or omit tree_spec_config."
        )
    return shape.target_verification_width


def validate_tree_state_slots(slots: int, mamba_type) -> None:
    """Reject draft trees that the current state path cannot serve yet.

    Triton verification accepts the whole tree in one call; the slot count is
    bounded by allocated state memory rather than a kernel token limit.
    """
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    if slots < 1:
        raise ValueError(f"a draft tree verifies at least one token per request, got slots={slots}.")
    if mamba_type is not MambaAttentionBackendEnum.GDN_ATTN:
        raise NotImplementedError(
            f"tree_spec_config is enabled but mamba_type={mamba_type} does not "
            "support draft-tree state rollback yet; only GDN_ATTN (Qwen GDN) is "
            "wired up. Disable tree_spec_config for this model."
        )


def tree_conv_width(
    mamba_type,
    conv_state_shape: tuple[int, ...],
    num_spec: int,
) -> int | None:
    """Short-conv kernel width behind a GDN conv-state shape.

    The conv state is ``(width - 1 + num_spec) x conv_dim`` and the conv
    dimension (``2 * key_dim + value_dim``) is orders of magnitude larger than
    the state length, so the smaller side of the 2-D state shape is the length
    to undo the speculation width on. Returns ``None`` for layers without a
    short conv (Mamba2, KDA) or an unexpected shape.
    """
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    if mamba_type is not MambaAttentionBackendEnum.GDN_ATTN:
        return None
    if len(conv_state_shape) != 2:
        return None
    width = min(conv_state_shape) - num_spec + 1
    if width < 2:
        raise ValueError(
            f"cannot recover the short-conv width from the state shape "
            f"{tuple(conv_state_shape)} with num_speculative_tokens={num_spec}."
        )
    return width


def _align_tree_mamba_page_size(page_size: int, spec: "MambaSpec", vllm_config: "VllmConfig") -> int:
    """Round a tree-expanded GDN page to the attention kernel block stride.

    The Ascend CUSTOM attention path uses 128-token kernel blocks. The
    scheduler block may contain several such kernel blocks (for Qwen3.8 it is
    896 tokens, i.e. seven blocks), and the combined Attention view divides
    every padded page by that count. Tree-only GDN columns are appended after
    the platform has selected the scheduler block, so round the expanded page
    here before it is shared with the Attention cache.
    """
    scheduler_block_size = getattr(getattr(vllm_config, "cache_config", None), "block_size", None)
    if not isinstance(scheduler_block_size, int) or scheduler_block_size <= 0:
        scheduler_block_size = _TREE_KERNEL_BLOCK_SIZE
    num_kernel_blocks = max(1, scheduler_block_size // _TREE_KERNEL_BLOCK_SIZE)
    alignment_bytes = math.lcm(num_kernel_blocks * get_dtype_size(spec.dtypes[0]), 4)
    return math.ceil(page_size / alignment_bytes) * alignment_bytes


def widen_mamba_spec_for_tree(spec: "MambaSpec", vllm_config: "VllmConfig", slots: int) -> "MambaSpec":
    """Widen the convolution state layout for tree verification."""
    validate_tree_state_slots(slots, spec.mamba_type)
    num_spec = vllm_config.speculative_config.num_speculative_tokens
    conv_shape = tuple(spec.shapes[0])
    width = tree_conv_width(spec.mamba_type, conv_shape, num_spec)
    extra_columns = slots - num_spec
    if width is None or extra_columns <= 0:
        return spec
    conv_dim = max(conv_shape)
    expected_columns = width - 1 + slots
    conv_shape = (conv_dim, expected_columns) if is_conv_state_dim_first() else (expected_columns, conv_dim)
    expanded = replace(spec, shapes=(conv_shape, *spec.shapes[1:]), page_size_padded=None)
    if not vllm_version_is("0.34.0"):
        # Native vLLM sizes the page from its named components instead of shapes.
        expanded = replace(
            expanded,
            component_specs=tuple(
                (name, replace(component, state_len=expected_columns))
                if isinstance(component, ConvComponentSpec)
                else (name, component)
                for name, component in expanded.component_specs
            ),
        )
    # New conv columns can occupy padding already reserved for shared attention
    # pages. Charge only the bytes beyond that floor, then align the block stride.
    page_size = max(spec.page_size_bytes, expanded.page_size_bytes)
    return replace(expanded, page_size_padded=_align_tree_mamba_page_size(page_size, expanded, vllm_config))


def compute_tree_init_state_indices(
    state_indices: torch.Tensor,
    resume_state_cursor: torch.Tensor,
    tree_parents: torch.Tensor,
    tree_num_nodes: torch.Tensor,
) -> torch.Tensor:
    """Per-token state page the recurrent kernel must load its initial state from.

    Args:
        state_indices: ``[R, slots]`` state pages written by this step, column
            ``j`` holding tree node ``j``'s state (``j == 0`` is the root, whose
            page carries the committed prefix state).
        resume_state_cursor: ``[R]`` resume cursor of the *previous* step, i.e.
            the accepted node ID plus one. ``slot = resume_state_cursor - 1``
            selects the page holding the state the next token continues from.
        tree_parents: ``[R, budget]`` parent node id of node ``slot + 1``
            (``0`` = root), straight from the tree layout.
        tree_num_nodes: ``[R]`` number of non-root nodes; ``0`` marks a row that
            was folded in from a prompt chunk rather than built as a tree.

    Returns:
        ``[R, slots]`` int32 page ids, in the same request/column order as
        ``state_indices``. The caller packs them token-major, because a row may
        verify fewer than ``slots`` tokens: see
        ``tree_attention.gdn_tree._pack_tree_rows_to_tokens``.

    A row folded in from a prompt chunk is a linear sequence whose token ``t``
    follows token ``t - 1``: pointing the table at that token's own page makes
    the kernel's "parent page == previous token page" test hit and keeps its
    in-register carry, i.e. the exact linear-chain behaviour.
    """
    rows, slots = state_indices.shape
    if slots - 1 > tree_parents.shape[1]:
        raise ValueError(
            f"state table has {slots} slots but the tree layout only carries "
            f"{tree_parents.shape[1]} parents; tree_spec_config.budget must "
            "match the state slot count."
        )
    parents = tree_parents[:rows, : slots - 1].to(torch.long)
    # Chain rows: node ``t`` (1-based) continues the token before it.
    chain_parents = torch.arange(1, slots, device=state_indices.device, dtype=torch.long) - 1
    parents = torch.where(tree_num_nodes[:rows, None] > 0, parents, chain_parents[None, :])
    resume_state_cursor = resume_state_cursor[:rows].to(torch.long)
    accepted_slot = (resume_state_cursor - 1).clamp(min=0).unsqueeze(1)
    root_init = torch.gather(state_indices, 1, accepted_slot)
    node_init = torch.gather(state_indices, 1, parents)
    init_state_indices = torch.cat((root_init, node_init), dim=1)
    return init_state_indices.to(torch.int32)


def tree_node_parents_depths(
    tree_parents: torch.Tensor,
    tree_num_nodes: torch.Tensor,
    slots: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-node parent ids and depths of the draft tree.

    Args:
        tree_parents: ``[R, budget]`` parent node id of node ``t + 1``, straight
            from the tree layout (see :func:`compute_tree_init_state_indices`).
        tree_num_nodes: ``[R]`` number of non-root nodes; ``0`` marks a row that
            was folded in from a prompt chunk and is a linear sequence.
        slots: number of nodes per request, i.e. ``1 + budget``.

    Returns:
        ``(parents, depths)``, both ``[R, slots]`` int64; the root's parent is
        ``-1``. Folded rows are chained (node ``t`` follows ``t - 1``) so they
        keep the batch-order window of the linear MTP chain.
    """
    rows = tree_parents.shape[0]
    device = tree_parents.device
    parents = torch.full((rows, slots), -1, dtype=torch.long, device=device)
    parents[:, 1:] = tree_parents[:rows, : slots - 1].to(torch.long)
    chain_parents = torch.arange(slots, dtype=torch.long, device=device) - 1
    parents = torch.where(tree_num_nodes[:rows, None] > 0, parents, chain_parents.expand(rows, slots))
    depths = torch.zeros((rows, slots), dtype=torch.long, device=device)
    for node in range(1, slots):
        # Every builder guarantees ``parent_id < node_id``, so a single forward
        # sweep resolves the whole depth table.
        parent_of_node = parents[:, node].clamp(min=0).unsqueeze(1)
        depths[:, node] = depths.gather(1, parent_of_node).squeeze(1) + 1
    return parents, depths


def _tree_conv_tap_rows(
    chain: torch.Tensor,
    depths: torch.Tensor,
    own_rows: torch.Tensor,
    request_ids: torch.Tensor,
    node_row_table: torch.Tensor,
    history_base: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Rows of the ``width`` conv taps of every target, oldest tap first.

    Args:
        chain: ``[N, width - 1]`` walk-up ancestors, column ``k`` being the
            ``k + 1``-th ancestor (parent first).
        depths: ``[N]`` depth of every target.
        own_rows: ``[N]`` row of the target's own activation.
        request_ids: ``[N]`` request each target belongs to.
        node_row_table: ``[R, slots]`` row of every node's activation.
        history_base: ``[R]`` row of the oldest committed activation.

    The rows index ``cat([committed, activations])``: the committed
    activations of the previous steps first (oldest first), this step's
    activations after.  A tap that falls before the root resolves to the
    committed history, which keeps the window of shallow nodes identical to the
    linear-chain window.
    """
    taps = width - 1
    tap_ids = torch.arange(taps, device=chain.device).unsqueeze(0)  # [1, K]
    # Result column j is tap j (oldest first), which walks the (width - 1 - j)
    # -th ancestor, i.e. chain column width - 2 - j: the walk-up table is read
    # with its columns reversed (column 0 of the reversed table is the deepest
    # ancestor). Clamped in range where the ancestor is missing (those entries
    # are discarded by the depth mask below).
    ancestor = node_row_table[
        request_ids.unsqueeze(1).expand(-1, taps),
        chain.flip(dims=[1]).clamp(min=0),
    ]
    # committed[n, j] = the committed-history row tap j lands on when the
    # chain of n runs past the root.
    committed = history_base[request_ids].unsqueeze(1) + (depths.unsqueeze(1) + tap_ids).clamp(max=width - 2)
    owned = depths.unsqueeze(1) >= width - 1 - tap_ids
    window = torch.where(owned, ancestor, committed)
    return torch.cat((window, own_rows.unsqueeze(1)), dim=1)


def compute_tree_conv_rows(
    tree_parents: torch.Tensor,
    tree_num_nodes: torch.Tensor,
    width: int,
    node_row_offset: int,
    row_widths: torch.Tensor | None = None,
    *,
    tree_depths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-token conv window of every node of a draft tree.

    Args:
        tree_parents: ``[R, budget]`` tree parents, as above.
        tree_num_nodes: ``[R]`` non-root node count, as above.
        width: short-conv kernel width; the window holds ``width`` taps.
        node_row_offset: first row of this step's activations inside the gather
            source; the ``R * (width - 1)`` committed rows precede it.
        row_widths: ``[R]`` tokens each request verifies, i.e. ``1 +`` its node
            count. ``None`` assumes the full ``1 + budget`` width. A row may
            verify fewer tokens -- the scheduler truncates a draft near
            ``max_model_len`` and the tree search can run out of candidates --
            and the layer reads the table by global token offset, so the rows
            are packed back to back.
        tree_depths: optional rootless ``[R, budget]`` depths from TreeLayout.
            Supplying them avoids reconstructing depths by walking every node.

    Returns:
        ``[R * slots, width]`` rows of the taps (oldest first) consumed by
        ``tree_causal_conv1d``, indexing
        ``cat([committed history, this step's activations])``. Only the first
        ``row_widths.sum()`` rows are meaningful; the layer slices the table by
        the token count of the spec batch, and for the full width every row is
        meaningful.

    Node ``t`` convolves over its own root-to-node chain: its parent, its
    grandparent, ... and, once the chain runs past the root, the committed
    activations of the previous steps.  Sibling and unrelated nodes never enter
    a node's window, which is what the linear-chain conv kernel gets wrong.
    """
    rows = tree_parents.shape[0]
    slots = tree_parents.shape[1] + 1
    device = tree_parents.device
    if row_widths is None:
        row_widths = torch.full((rows,), slots, dtype=torch.long, device=device)
    else:
        # Validated before the device transfer (a CPU tensor here), because a
        # device-side ``bool(...)`` would synchronize the stream.
        row_widths = row_widths.reshape(-1)
        if row_widths.numel() != rows:
            raise ValueError(f"row_widths must hold {rows} widths, got {row_widths.numel()}.")
        if bool(((row_widths < 1) | (row_widths > slots)).any()):
            raise ValueError(f"every draft-tree row verifies between 1 and {slots} tokens, got {row_widths.tolist()}.")
        row_widths = row_widths.to(device=device, dtype=torch.long)
    if tree_depths is None:
        parents, depths = tree_node_parents_depths(tree_parents, tree_num_nodes, slots)
    else:
        if tree_depths.shape != tree_parents.shape:
            raise ValueError("TreeLayout depths must match the rootless parent table shape.")
        parents = torch.full((rows, slots), -1, dtype=torch.long, device=device)
        parents[:, 1:] = tree_parents.to(torch.long)
        chain_parents = torch.arange(slots, dtype=torch.long, device=device) - 1
        is_tree = tree_num_nodes[:rows, None] > 0
        parents = torch.where(is_tree, parents, chain_parents.expand(rows, slots))
        depths = torch.cat(
            (torch.zeros((rows, 1), dtype=torch.long, device=device), tree_depths.to(device=device, dtype=torch.long)),
            dim=1,
        )
        depths = torch.where(is_tree, depths, (chain_parents + 1).expand(rows, slots))
    # Walk-up ancestors: column ``k`` is the ``k + 1``-th ancestor. ``clamp``
    # keeps the gather in range where an ancestor is missing; those entries are
    # discarded by the depth test in _tree_conv_tap_rows.
    chain = [parents]
    for _ in range(width - 2):
        chain.append(torch.gather(parents, 1, chain[-1].clamp(min=0)))
    chain = torch.stack(chain, dim=2)

    # Token-major packing: token p of the step sits at the packed offset
    # of its request's cell range.

    starts = torch.cumsum(row_widths, dim=0) - row_widths
    ends = starts + row_widths
    positions = torch.arange(rows * slots, device=device)
    token_rows = (positions.unsqueeze(1) >= ends.unsqueeze(0)).sum(dim=1).clamp(max=rows - 1)
    token_cols = (positions - starts[token_rows]).clamp(max=slots - 1)
    node_row_table = node_row_offset + starts.unsqueeze(1) + torch.arange(slots, device=device).unsqueeze(0)

    window_rows = _tree_conv_tap_rows(
        chain=chain[token_rows, token_cols],
        depths=depths[token_rows, token_cols],
        own_rows=node_row_offset + positions,
        request_ids=token_rows,
        node_row_table=node_row_table,
        history_base=torch.arange(rows, device=device) * (width - 1),
        width=width,
    )
    return window_rows.to(torch.int32)


def compute_tree_prefix_source(
    path_node_ids: torch.Tensor,
    num_sampled: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Committed-history columns the next step has to read its window from.

    The committed history is the ``width - 1`` activations *ending at* the token
    the next step's root continues from, i.e. the last node the sampler accepted.
    ``num_sampled`` counts the accepted
    tokens including the trailing resample, so that node sits at tree depth
    ``num_sampled - 1``: depth ``0`` is the root, once no draft node was accepted.
    ``path_node_ids[req, k]`` holds the accept-walk node of depth ``k + 1``, i.e.
    the last accepted node at index ``num_sampled - 2``.

    A tap of the window is therefore resolved by its tree depth ``d``:

    * ``d >= 1``: the accepted node of that depth, stored by this step in node
      column ``width - 1 + node id``;
    * ``d == 0``: the root, node column ``width - 1`` -- its activation is this
      step's first token, so it is *not* one of the committed columns;
    * ``d < 0``: the activation ``-d`` tokens before the root, i.e. committed
      column ``width - 1 + d``, which already holds it.

    A row the sampler left without a path (``num_sampled == 0``, a prompt chunk
    folded into the spec batch) maps the committed columns onto themselves: the
    chain op already left the history its root continues from.

    Args:
        path_node_ids: ``[R, path_capacity]`` accepted node IDs in depth order.
        num_sampled: ``[R]`` accepted token count including the resample.
        width: short-conv kernel width.

    Returns:
        ``[R, width - 1]`` int32 conv-state columns, oldest first.
    """
    rows = num_sampled.shape[0]
    device = num_sampled.device
    # Depth of the last accepted node; ``-1`` marks a row the sampler skipped, so
    # that its taps land on the committed columns themselves.
    last_depth = (num_sampled.to(torch.long) - 1).clamp(min=-1).unsqueeze(1)
    depth = last_depth - (width - 2) + torch.arange(width - 1, device=device).unsqueeze(0)
    # Only the node taps (``depth >= 1``) are looked up in the path: its entry
    # ``depth - 1`` is exactly the node of that depth. The lower entries are
    # masked out below, so the clamped index only has to stay in range.
    node_ids = path_node_ids[:rows].to(torch.long).gather(1, (depth - 1).clamp(min=0))
    return torch.where(depth >= 1, width - 1 + node_ids, width - 1 + depth).to(torch.int32)


# ---------------------------------------------------------------------------
# Indexed verification plans for draft trees
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TreeVerifyPlan:
    """One indexed recurrent verify of a fixed-width [rows, slots] token grid.

    The index tables are flat, but each row occupies ``slots`` cells. Active
    cells map to packed tokens and physical state pages. Padding cells carry
    invalid state page IDs and point past the real output into scratch space.
    ``actual_seq_lengths`` stores a leading zero followed by one token count per
    row, so the kernel skips padding and zero-length graph rows.
    """

    rows: int
    slots: int
    token_indices: torch.Tensor
    state_indices: torch.Tensor
    init_state_indices: torch.Tensor
    out_indices: torch.Tensor
    actual_seq_lengths: torch.Tensor

    def copy_into(self, destination: "TreeVerifyPlan") -> None:
        """Refresh the data that a full graph reads by address."""
        destination.token_indices.copy_(self.token_indices)
        # Uniform BS1 graphs may already use the same group's state-page buffers.
        if destination.state_indices.data_ptr() != self.state_indices.data_ptr():
            destination.state_indices.copy_(self.state_indices)
        if destination.init_state_indices.data_ptr() != self.init_state_indices.data_ptr():
            destination.init_state_indices.copy_(self.init_state_indices)
        destination.out_indices.copy_(self.out_indices)
        destination.actual_seq_lengths.copy_(self.actual_seq_lengths)


@dataclass
class TreeVerifyPlanBuffers:
    """Graph-owned buffers sized to the builder's maximum row capacity."""

    token_indices: torch.Tensor
    state_indices: torch.Tensor
    init_state_indices: torch.Tensor
    out_indices: torch.Tensor
    actual_seq_lengths: torch.Tensor

    def views(self, rows: int, slots: int) -> TreeVerifyPlan:
        cells = rows * slots
        return TreeVerifyPlan(
            rows=rows,
            slots=slots,
            token_indices=self.token_indices[:cells],
            state_indices=self.state_indices[:cells],
            init_state_indices=self.init_state_indices[:cells],
            out_indices=self.out_indices[:cells],
            actual_seq_lengths=self.actual_seq_lengths[: rows + 1],
        )

    def zero_lengths(self) -> None:
        """Skip all rows when replaying an inactive speculative branch."""
        self.actual_seq_lengths.zero_()


def allocate_tree_verify_plan_buffers(slots: int, rows: int, device: torch.device) -> TreeVerifyPlanBuffers:
    cells = rows * slots
    return TreeVerifyPlanBuffers(
        token_indices=torch.empty(cells, dtype=torch.long, device=device),
        state_indices=torch.empty(cells, dtype=torch.int32, device=device),
        init_state_indices=torch.empty(cells, dtype=torch.int32, device=device),
        out_indices=torch.empty(cells, dtype=torch.long, device=device),
        actual_seq_lengths=torch.empty(rows + 1, dtype=torch.int32, device=device),
    )


@dataclass
class TreeRecoverBuffers:
    """Graph-stable RecoverSSM tree tables owned by one cache group's builder.

    Allocated once at the builder's maximum row capacity; FULL graph replays
    read these buffers by address, so the tensors are never reallocated.
    """

    state_pages: torch.Tensor
    parent_slots: torch.Tensor
    visit_order: torch.Tensor
    visit_scratch: torch.Tensor
    branch_index: torch.Tensor
    root_state_indices: torch.Tensor
    row_mask: torch.Tensor


@dataclass(frozen=True)
class TreeRecoverTables:
    """One step's ``[rows, ...]`` views of the graph-stable tree tables."""

    state_pages: torch.Tensor
    parent_slots: torch.Tensor
    visit_order: torch.Tensor
    branch_index: torch.Tensor
    root_state_indices: torch.Tensor
    row_mask: torch.Tensor


def compute_tree_verify_plan(
    row_widths: torch.Tensor,
    state_indices: torch.Tensor,
    init_state_indices: torch.Tensor,
    scratch_base: int,
) -> TreeVerifyPlan:
    """Map a ragged packed batch onto the indexed kernel's fixed-width grid.

    The builder validates each active row length on the host and supplies a
    width of zero for graph padding. Both state tables are in packed token
    order. The unused grid cells can point to token zero for input and unique
    scratch indices for output because the kernel never visits them.
    """
    if state_indices.ndim != 2 or init_state_indices.shape != state_indices.shape:
        raise ValueError(
            f"the state tables must be a pair of [rows, slots] tensors, got "
            f"{tuple(state_indices.shape)} and {tuple(init_state_indices.shape)}."
        )
    if scratch_base < 0:
        raise ValueError(f"the output scratch base must be non-negative, got {scratch_base}.")

    rows, slots = state_indices.shape
    device = state_indices.device
    widths = row_widths.to(device=device, dtype=torch.long).reshape(-1)
    if widths.numel() != rows:
        raise ValueError(f"got {widths.numel()} row widths for {rows} state rows.")

    token_starts = torch.cumsum(widths, dim=0) - widths
    columns = torch.arange(slots, device=device, dtype=torch.long)
    active = (columns < widths[:, None]).reshape(-1)
    packed_tokens = (token_starts[:, None] + columns).reshape(-1)
    token_indices = torch.where(active, packed_tokens, 0)
    scratch_indices = torch.arange(rows * slots, device=device, dtype=torch.long) + scratch_base
    actual_seq_lengths = torch.cat((torch.zeros(1, dtype=torch.int32, device=device), widths.to(torch.int32)))

    return TreeVerifyPlan(
        rows=rows,
        slots=slots,
        token_indices=token_indices,
        state_indices=torch.where(active, state_indices.reshape(-1).index_select(0, token_indices), -1),
        init_state_indices=torch.where(active, init_state_indices.reshape(-1).index_select(0, token_indices), -1),
        out_indices=torch.where(active, token_indices, scratch_indices),
        actual_seq_lengths=actual_seq_lengths,
    )


@dataclass(frozen=True)
class SharedGDNTreeMetadata:
    """Logical metadata for complete uniform verification rows, before physical page binding.

    A model state's prepare_attn owns this object for one step. Builders bind
    their own page tables, then retain their existing graph-stable copy targets.
    """

    slots: int
    conv_width: int
    init_state_columns: torch.Tensor
    conv_window_rows: torch.Tensor
    conv_prefix_src: torch.Tensor
    request_id: str | tuple[str, ...] | None = None
    page_batch: "GDNTreePageBatch | None" = field(default=None, repr=False, compare=False)
    # Which rows carry a live draft tree (``num_nodes > 0``); linear rows keep
    # the chain convention and must not feed the RecoverSSM commit kernels.
    row_mask: torch.Tensor | None = field(default=None, repr=False, compare=False)
    # Monotonic creation stamp: every cache group's builder refreshes the
    # same tree each step, so they use this stamp to dedupe the shared
    # visit-order computation down to one kernel launch (followers copy).
    seq: int = field(default=0, compare=False)
    _written_graph_inputs: set[int] = field(default_factory=set, init=False, repr=False, compare=False)
    _creation_seq = 0

    @classmethod
    def create(
        cls,
        parents: torch.Tensor,
        num_nodes: torch.Tensor,
        depths: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        prev_path_node_ids: torch.Tensor,
        prev_num_sampled: torch.Tensor,
        conv_width: int,
        *,
        request_id: str | tuple[str, ...] | None = None,
        use_fused_topology: bool = False,
        page_batch: "GDNTreePageBatch | None" = None,
        with_row_mask: bool = False,
    ) -> "SharedGDNTreeMetadata":
        if parents.ndim != 2 or not parents.shape[0] or not parents.shape[1]:
            raise ValueError("Shared GDN tree metadata requires rootless parents [rows, budget].")
        cls._creation_seq += 1
        rows = parents.shape[0]
        if depths.shape != parents.shape:
            raise ValueError("TreeLayout depths must have the same shape as parents.")
        if any(tensor.shape != (rows,) for tensor in (num_nodes, num_accepted_tokens, prev_num_sampled)):
            raise ValueError("Shared GDN tree counts must have shape [rows].")
        if prev_path_node_ids.ndim != 2 or prev_path_node_ids.shape[0] != rows:
            raise ValueError("The previous accepted path must have shape [rows, path_capacity].")
        if conv_width < 1:
            raise ValueError("The GDN convolution width must be positive.")

        slots = parents.shape[1] + 1
        device = parents.device
        if (
            use_fused_topology
            and device.type == "npu"
            and slots <= 64
            and 2 <= conv_width <= 5
            and prev_path_node_ids.shape[1] >= slots - 1
            and all(
                t.device == device and t.dtype in (torch.int32, torch.int64)
                for t in (parents, num_nodes, depths, num_accepted_tokens, prev_path_node_ids, prev_num_sampled)
            )
        ):
            from vllm_ascend.ops.triton.spec_decode.tree.gdn_tree_topology import build_gdn_tree_state_and_conv_indices

            init_state_columns, conv_window_rows, conv_prefix_source_rows = build_gdn_tree_state_and_conv_indices(
                parents, num_nodes, depths, num_accepted_tokens, prev_path_node_ids, prev_num_sampled, conv_width
            )
            return cls(
                slots,
                conv_width,
                init_state_columns,
                conv_window_rows,
                conv_prefix_source_rows,
                request_id=request_id,
                page_batch=page_batch,
                row_mask=num_nodes > 0 if with_row_mask else None,
                seq=cls._creation_seq,
            )
        chain_parents = torch.arange(slots - 1, device=device, dtype=torch.long)
        parent_columns = torch.where(num_nodes[:, None] > 0, parents.to(torch.long), chain_parents[None, :])
        root_column = (num_accepted_tokens.to(torch.long) - 1).clamp(min=0).unsqueeze(1)
        init_state_columns = torch.cat((root_column, parent_columns), dim=1)
        return cls(
            slots=slots,
            page_batch=page_batch,
            conv_width=conv_width,
            request_id=request_id,
            row_mask=num_nodes > 0 if with_row_mask else None,
            seq=cls._creation_seq,
            init_state_columns=init_state_columns,
            conv_window_rows=compute_tree_conv_rows(
                parents,
                num_nodes,
                conv_width,
                rows * (conv_width - 1),
                tree_depths=depths,
            ),
            conv_prefix_src=compute_tree_prefix_source(prev_path_node_ids, prev_num_sampled, conv_width),
        )

    @property
    def rows(self) -> int:
        return self.init_state_columns.shape[0]

    def _check_state_table(self, state_indices: torch.Tensor) -> None:
        if state_indices.shape != (self.rows, self.slots):
            raise ValueError(
                f"Expected a complete state table [{self.rows}, {self.slots}], got {tuple(state_indices.shape)}."
            )
        if state_indices.device != self.init_state_columns.device:
            raise ValueError("Shared GDN topology and group state pages must be on the same device.")

    def bind_init_state_indices(self, state_indices: torch.Tensor) -> torch.Tensor:
        """Resolve shared logical parents against this group's physical pages."""
        self._check_state_table(state_indices)
        return state_indices.gather(1, self.init_state_columns).to(torch.int32)

    @cached_property
    def _verify_geometry(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.init_state_columns.device
        token_indices = torch.arange(self.rows * self.slots, dtype=torch.long, device=device)
        actual_seq_lengths = torch.zeros(self.rows + 1, dtype=torch.int32, device=device)
        actual_seq_lengths[1:].fill_(self.slots)
        return token_indices, actual_seq_lengths

    def bind_plan(
        self,
        state_indices: torch.Tensor,
        init_state_indices: torch.Tensor,
    ) -> TreeVerifyPlan:
        """Bind complete rows in token order to this group's physical pages."""
        self._check_state_table(state_indices)
        self._check_state_table(init_state_indices)
        token_indices, actual_seq_lengths = self._verify_geometry
        return TreeVerifyPlan(
            rows=self.rows,
            slots=self.slots,
            token_indices=token_indices,
            state_indices=state_indices.reshape(-1),
            init_state_indices=init_state_indices.reshape(-1),
            out_indices=token_indices,
            actual_seq_lengths=actual_seq_lengths,
        )


def maybe_widen_mamba_spec(spec, configs, layer_name, vllm_config):
    from vllm_ascend.attention.tree_attention.common_tree import gdn_tree_recoverssm_enabled

    tree_slots = tree_state_slot_count(vllm_config)
    if tree_slots is None:
        return spec
    # The root uses the running-state page. Reserve the remaining
    # pages for the RecoverSSM ring or for all non-root nodes.
    tree_blocks = (
        RECOVERSSM_STATE_RING_BLOCKS if gdn_tree_recoverssm_enabled(vllm_config) else tree_slots
    ) - 1
    if vllm_version_is("0.34.0"):
        from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec

        assert isinstance(spec, LegacyMambaSpec)
        if spec.num_speculative_blocks != tree_blocks:
            spec = replace(spec, num_speculative_blocks=tree_blocks)
    else:
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        layer_config = configs[layer_name]
        manager = layer_config.manager_config
        params = manager.params
        assert isinstance(params, MambaManager.Params)
        if params.num_speculative_blocks != tree_blocks:
            configs[layer_name] = replace(
                layer_config,
                manager_config=manager.replace_params(num_speculative_blocks=tree_blocks),
            )
    return widen_mamba_spec_for_tree(spec, vllm_config, tree_slots)
