# SPDX-License-Identifier: Apache-2.0
"""GDN tree state pages, topology indices and short convolution.

One program owns a request and a block of channels. It loads the committed
history before writing, since the sources can be the previous verification's
node activations. It then computes each node's convolution in tree order and
stores the current activations for the next step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBuilder

# Channel blocks per request. The fused kernel walks a request's nodes in one
# program, so the parallel dimension is the channels.
CHANNEL_BLOCKS = 8
MIN_CHANNELS_PER_PROGRAM = 128
MAX_CHANNELS_PER_PROGRAM = 1024
# Anchored columns the kernel keeps in registers. GDN short convs are
# ``width=4`` (three committed columns).
MAX_HISTORY_COLUMNS = 4
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _channels_per_program(conv_dim: int) -> int:
    """Power-of-two channel tile that keeps ``CHANNEL_BLOCKS`` requests busy."""
    wanted = max(MIN_CHANNELS_PER_PROGRAM, triton.cdiv(conv_dim, CHANNEL_BLOCKS))
    return min(MAX_CHANNELS_PER_PROGRAM, triton.next_power_of_2(wanted))


def _num_warps(channels: int) -> int:
    """Match the warp count to the channel tile size."""
    return max(1, min(8, channels // MIN_CHANNELS_PER_PROGRAM))


def _state_layout(conv_state: torch.Tensor) -> tuple[int, int, int]:
    """Return ``(dim_stride, column_stride, columns)`` of a conv-state page.

    ``is_conv_state_dim_first()`` decides whether a page is ``[dim, width]`` or
    ``[width, dim]``; both layouts keep one of the two axes contiguous and only
    the strides differ, so the kernel takes them as arguments.
    """
    if is_conv_state_dim_first():
        return conv_state.stride(1), conv_state.stride(2), conv_state.shape[2]
    return conv_state.stride(2), conv_state.stride(1), conv_state.shape[1]


def _supports_tensor_layout(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    window_rows: torch.Tensor,
    prefix_src: torch.Tensor,
) -> bool:
    """Check the dtypes and layouts used by the Tree convolution."""
    if x.dim() != 2 or conv_state.dim() != 3:
        return False
    if x.dtype != conv_state.dtype or x.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight.dim() != 2 or window_rows.dim() != 2 or prefix_src.dim() != 2:
        return False
    tokens, conv_dim = x.shape
    if tokens == 0 or conv_dim == 0 or conv_dim != conv_state.shape[1 if is_conv_state_dim_first() else 2]:
        return False
    width = window_rows.shape[1]
    if weight.shape != (conv_dim, width) or prefix_src.shape[1] != width - 1:
        return False
    if not 1 <= width - 1 <= MAX_HISTORY_COLUMNS:
        return False
    if window_rows.shape[0] < tokens or window_rows.dtype != torch.int32 or not window_rows.is_contiguous():
        return False
    if prefix_src.dtype != torch.int32 or not prefix_src.is_contiguous():
        return False
    if query_start_loc.dim() != 1 or not query_start_loc.is_contiguous():
        return False
    rows = query_start_loc.numel() - 1
    if rows < 1 or prefix_src.shape[0] < rows:
        return False
    if cache_indices.dim() != 2 or not cache_indices.is_contiguous() or cache_indices.shape[0] < rows:
        return False
    # The reserved node columns must hold every token, else a row would lose
    # tokens to the loop bound instead of being reported.
    _, _, columns = _state_layout(conv_state)
    nodes = columns - (width - 1)
    return nodes >= 1 and tokens <= rows * nodes


@triton.jit
def _tree_conv_kernel(
    x_ptr,
    out_ptr,
    state_ptr,
    cache_ptr,
    query_start_loc_ptr,
    window_ptr,
    prefix_ptr,
    weight_ptr,
    bias_ptr,
    stride_x_row: tl.int64,
    stride_x_dim: tl.int64,
    stride_out_row: tl.int64,
    stride_out_dim: tl.int64,
    stride_page: tl.int64,
    stride_dim: tl.int64,
    stride_column: tl.int64,
    stride_weight_dim: tl.int64,
    stride_weight_column: tl.int64,
    history_rows,
    cache_last,
    token_last,
    nodes,
    conv_dim: tl.constexpr,
    width: tl.constexpr,
    has_bias: tl.constexpr,
    with_activation: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Anchor one request's history and emit every node's short-conv output.

    ``prefix_ptr`` names, per request, the source column of each committed
    column (oldest first): the activations ending at the node the sampler
    accepted last step. ``window_ptr`` names ``width`` source rows per token;
    rows below ``history_rows`` resolve to a committed column, the rest to this
    step's activations. One program owns the request's page slice, so the anchor
    reads every source before it stores and the node walk resolves its window
    from those registers.
    """
    row = tl.program_id(0)
    lane = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    channel = lane < conv_dim
    start = tl.load(query_start_loc_ptr + row).to(tl.int64)
    end = tl.load(query_start_loc_ptr + row + 1).to(tl.int64)
    # A zero-length row is a full-graph padding request: it owns no page.
    live = channel & (end > start)
    # ``cache_indices`` is packed token-major, so a request's page sits at its
    # first token. Padding rows may carry a null page; clamp for the address.
    page = tl.maximum(tl.load(cache_ptr + tl.minimum(start, cache_last)).to(tl.int64), 0)
    base = state_ptr + page * stride_page + lane.to(tl.int64) * stride_dim

    # Anchor: stage every committed column in registers, then store. Two columns
    # may share a source, so no source may be overwritten before all are read.
    prefix = prefix_ptr + row * (width - 1)
    source_0 = tl.load(prefix).to(tl.int64)
    anchor_0 = tl.load(base + source_0 * stride_column, mask=live, other=0.0)
    if width > 2:
        source_1 = tl.load(prefix + 1).to(tl.int64)
        anchor_1 = tl.load(base + source_1 * stride_column, mask=live, other=0.0)
    if width > 3:
        source_2 = tl.load(prefix + 2).to(tl.int64)
        anchor_2 = tl.load(base + source_2 * stride_column, mask=live, other=0.0)
    if width > 4:
        source_3 = tl.load(prefix + 3).to(tl.int64)
        anchor_3 = tl.load(base + source_3 * stride_column, mask=live, other=0.0)
    tl.store(base, anchor_0, mask=live)
    if width > 2:
        tl.store(base + stride_column, anchor_1, mask=live)
    if width > 3:
        tl.store(base + 2 * stride_column, anchor_2, mask=live)
    if width > 4:
        tl.store(base + 3 * stride_column, anchor_3, mask=live)

    # One weight vector per tap, reused across the nodes of this request.
    weight_0 = tl.load(weight_ptr + lane.to(tl.int64) * stride_weight_dim, mask=channel, other=0.0).to(tl.float32)
    if width > 1:
        weight_1 = tl.load(
            weight_ptr + lane.to(tl.int64) * stride_weight_dim + stride_weight_column,
            mask=channel,
            other=0.0,
        ).to(tl.float32)
    if width > 2:
        weight_2 = tl.load(
            weight_ptr + lane.to(tl.int64) * stride_weight_dim + 2 * stride_weight_column,
            mask=channel,
            other=0.0,
        ).to(tl.float32)
    if width > 3:
        weight_3 = tl.load(
            weight_ptr + lane.to(tl.int64) * stride_weight_dim + 3 * stride_weight_column,
            mask=channel,
            other=0.0,
        ).to(tl.float32)
    if width > 4:
        weight_4 = tl.load(
            weight_ptr + lane.to(tl.int64) * stride_weight_dim + 4 * stride_weight_column,
            mask=channel,
            other=0.0,
        ).to(tl.float32)
    if has_bias:
        bias = tl.load(bias_ptr + lane, mask=channel, other=0.0).to(tl.float32)

    history_base = row * (width - 1)
    # A row cannot hold more tokens than the batch, so ``tokens`` also bounds the
    # node walk; a full-graph batch keeps the whole reserved width.
    for node in range(0, nodes):
        row_live = node < end - start
        node_live = channel & row_live
        # ``node`` walks the request's reserved node columns, so a short row
        # leaves trailing iterations without a token; they read a clamped token
        # and mask every store, which keeps the walk independent of tree width.
        token = tl.minimum(start + node, token_last)
        # Match the native kernel: FP32 products and accumulation in tap order.
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for tap in tl.static_range(width):
            source = tl.load(window_ptr + token * width + tap).to(tl.int64)
            column = source - history_base
            committed = source < history_rows
            # A committed tap is one of the anchored columns, which are still in
            # registers: select it instead of reading the page this program just
            # stored to.
            if width == 2:
                staged = anchor_0
            elif width == 3:
                staged = tl.where(column == 0, anchor_0, anchor_1)
            elif width == 4:
                staged = tl.where(column == 0, anchor_0, tl.where(column == 1, anchor_1, anchor_2))
            else:
                staged = tl.where(
                    column == 0,
                    anchor_0,
                    tl.where(column == 1, anchor_1, tl.where(column == 2, anchor_2, anchor_3)),
                )
            activation = tl.load(
                x_ptr + (source - history_rows) * stride_x_row + lane.to(tl.int64) * stride_x_dim,
                mask=node_live & (source >= history_rows),
                other=0.0,
            )
            if tap == 0:
                weight = weight_0
            elif tap == 1:
                weight = weight_1
            elif tap == 2:
                weight = weight_2
            elif tap == 3:
                weight = weight_3
            else:
                weight = weight_4
            acc += tl.where(committed, staged, activation).to(tl.float32) * weight
        if has_bias:
            acc += bias
        if with_activation:
            acc = acc * tl.sigmoid(acc)
        tl.store(
            out_ptr + token * stride_out_row + lane.to(tl.int64) * stride_out_dim,
            acc.to(out_ptr.dtype.element_ty),
            mask=node_live,
        )
        # Keep this node's activation at column ``width - 1 + node``: the next
        # step's anchor reads it as the accepted node's history. Columns past a
        # row's nodes keep the previous step's values and are never read.
        own = tl.load(
            x_ptr + token * stride_x_row + lane.to(tl.int64) * stride_x_dim,
            mask=node_live,
            other=0.0,
        )
        tl.store(base + (width - 1 + node) * stride_column, own, mask=node_live)


def tree_causal_conv1d_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    window_rows: torch.Tensor,
    prefix_src: torch.Tensor,
    bias: torch.Tensor | None,
    activation: bool,
) -> torch.Tensor:
    """Compute Tree convolution and update the request's running state in place."""
    if x.device.type != "npu" or not _supports_tensor_layout(
        x, weight, conv_state, cache_indices, query_start_loc, window_rows, prefix_src
    ):
        raise ValueError("Unsupported GDN Tree convolution layout")
    tokens, conv_dim = x.shape
    width = window_rows.shape[1]
    rows = query_start_loc.numel() - 1
    dim_stride, column_stride, columns = _state_layout(conv_state)
    channels = _channels_per_program(conv_dim)
    cache = cache_indices.reshape(-1)
    out = torch.empty((tokens, conv_dim), dtype=x.dtype, device=x.device)
    _tree_conv_kernel[(rows, triton.cdiv(conv_dim, channels))](
        x,
        out,
        conv_state,
        cache,
        query_start_loc,
        window_rows,
        prefix_src,
        weight,
        bias if bias is not None else x,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        conv_state.stride(0),
        dim_stride,
        column_stride,
        weight.stride(0),
        weight.stride(1),
        rows * (width - 1),
        # Last addressable entry of the packed page table and of the token
        # tables: padding rows still evaluate an address but store nothing.
        cache.numel() - 1,
        tokens - 1,
        # Reserved node columns, bounded by the token count (a row cannot hold
        # more tokens than the whole batch).
        min(columns - (width - 1), tokens),
        conv_dim=conv_dim,
        width=width,
        has_bias=bias is not None,
        with_activation=bool(activation),
        BLOCK=channels,
        num_warps=_num_warps(channels),
    )
    return out


# Refresh the private recurrent-state pages of compatible GDN groups in one launch.
@triton.jit
def _refresh_gdn_tree_state_page_indices_kernel(pointers, columns, SLOTS: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns both outputs of one group, including their partial tail.
    row = pointers + 3 * tl.program_id(0)
    src = tl.load(row).to(tl.pointer_type(tl.int32))
    dst = tl.load(row + 1).to(tl.pointer_type(tl.int32))
    init = tl.load(row + 2).to(tl.pointer_type(tl.int32))
    i = tl.arange(0, BLOCK)
    parent = tl.load(columns + i, mask=i < SLOTS, other=0).to(tl.int32)
    tl.store(dst + i, tl.load(src + i, mask=i < SLOTS, other=0), mask=i < SLOTS)
    tl.store(init + i, tl.load(src + parent, mask=i < SLOTS, other=0), mask=i < SLOTS)


class GDNTreePagePointers:
    """Model-owned address table. Page values and logical parents change every step."""

    def __init__(self):
        self.signature = ()
        self.pointers = None
        self.buffers = ()

    def refresh(self, columns, rows):
        signature = tuple((src.data_ptr(), dst.data_ptr(), init.data_ptr()) for src, dst, init in rows)
        if self.signature != signature:
            outputs = [ptr for _, dst, init in signature for ptr in (dst, init)]
            if len(set(outputs)) != len(outputs) or set(outputs).intersection(src for src, _, _ in signature):
                raise ValueError("GDN groups require private output page tables")
            host = torch.tensor(signature, device="cpu", dtype=torch.int64, pin_memory=True)
            self.pointers = host.to(columns.device, non_blocking=True)
            self.buffers = tuple(rows)  # Keep the allocations referenced by the device pointer table alive.
            self.signature = signature
        slots = columns.numel()
        _refresh_gdn_tree_state_page_indices_kernel[(len(rows),)](
            self.pointers, columns, slots, triton.next_power_of_2(slots), multibuffer=False, unit_flag=False
        )


class GDNTreePageBatch:
    """One complete verification row; finish page writes before graph replay."""

    def __init__(self, pointers: GDNTreePagePointers):
        self.pointers = pointers
        self.rows = []
        self.finalizers = []

    def add(self, columns, src, builder: "AscendGDNHostMetadataBuilder", metadata: "GDNAttentionMetadata") -> bool:
        dst = metadata.spec_state_indices_tensor
        init = metadata.spec_decode_metadata.init_state_indices
        slots = columns.numel()
        if (
            src.device.type != "npu"
            or not (src.device == columns.device == dst.device == init.device)
            or not (src.dtype == dst.dtype == init.dtype == torch.int32)
            or columns.dtype not in (torch.int64, torch.int32)
            or slots < 2
            or not (columns.shape == dst.shape == init.shape == (1, slots))
            or src.ndim != 2
            or src.shape[0] != 1
            or src.shape[1] < slots
            or not (src.stride(1) == columns.stride(1) == dst.stride(1) == init.stride(1) == 1)
        ):
            return False
        self.rows.append((src, dst, init))
        self.finalizers.append((builder, metadata))
        return True

    def finish(self, columns):
        if self.rows:
            self.pointers.refresh(columns, self.rows)
            # Convolution finalization can read the newly written page indices.
            for builder, metadata in self.finalizers:
                builder._finalize_metadata(metadata)
            self.rows.clear()
            self.finalizers.clear()


# Initial-state columns and short-convolution indices for uniform verification rows.
@triton.jit
def _gdn_tree_topology_kernel(
    parents,
    node_count,
    depths,
    accepted,
    previous_path,
    sampled,
    init_columns,
    window_rows,
    prefix_src,
    PARENT_ROW_STRIDE: tl.constexpr,
    DEPTH_ROW_STRIDE: tl.constexpr,
    PATH_ROW_STRIDE: tl.constexpr,
    COUNT_STRIDE: tl.constexpr,
    ACCEPTED_STRIDE: tl.constexpr,
    SAMPLED_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    PARENT_STRIDE: tl.constexpr,
    DEPTH_STRIDE: tl.constexpr,
    PATH_STRIDE: tl.constexpr,
    PATH_CAPACITY: tl.constexpr,
    SLOTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    parents += row * PARENT_ROW_STRIDE
    depths += row * DEPTH_ROW_STRIDE
    previous_path += row * PATH_ROW_STRIDE
    node_count += row * COUNT_STRIDE
    accepted += row * ACCEPTED_STRIDE
    sampled += row * SAMPLED_STRIDE
    init_columns += row * SLOTS
    window_rows += row * SLOTS * WIDTH
    prefix_src += row * (WIDTH - 1)
    history_base = row * (WIDTH - 1)
    activation_base = ROWS * (WIDTH - 1) + row * SLOTS
    node = tl.arange(0, BLOCK)
    live_child = (node > 0) & (node < SLOTS)
    child = tl.maximum(0, node - 1)
    is_tree = tl.load(node_count) > 0
    parent = tl.load(parents + child * PARENT_STRIDE, mask=live_child, other=0)
    parent = tl.where(is_tree, parent, node - 1)
    root_column = tl.maximum(tl.load(accepted) - 1, 0)
    tl.store(init_columns + node, tl.where(node == 0, root_column, parent).to(tl.int64), mask=node < SLOTS)

    depth = tl.load(depths + child * DEPTH_STRIDE, mask=live_child, other=0)
    depth = tl.where(is_tree, depth, node)
    # All requests' committed history precedes the token-major activations.
    tl.store(window_rows + node * WIDTH + WIDTH - 1, activation_base + node, mask=node < SLOTS)
    ancestor = parent
    for distance in tl.static_range(1, WIDTH):
        tap = WIDTH - 1 - distance
        history = tl.minimum(WIDTH - 2, depth + tap)
        src = tl.where(depth >= distance, activation_base + ancestor, history_base + history)
        tl.store(window_rows + node * WIDTH + tap, src, mask=node < SLOTS)
        grandparent = tl.load(
            parents + tl.maximum(0, ancestor - 1) * PARENT_STRIDE, mask=(ancestor > 0) & (ancestor < SLOTS), other=0
        )
        ancestor = tl.where(is_tree, grandparent, ancestor - 1)

    last_depth = tl.maximum(-1, tl.load(sampled) - 1)
    tap_depth = last_depth - (WIDTH - 2) + node
    path_node = tl.load(
        previous_path + tl.maximum(0, tap_depth - 1) * PATH_STRIDE,
        mask=(node < WIDTH - 1) & (tap_depth >= 1) & (tap_depth <= PATH_CAPACITY),
        other=0,
    )
    conv_prefix_source_rows = WIDTH - 1 + tl.where(tap_depth >= 1, path_node, tap_depth)
    tl.store(prefix_src + node, conv_prefix_source_rows, mask=node < WIDTH - 1)


def build_gdn_tree_state_and_conv_indices(parents, num_nodes, depths, accepted, previous_path, sampled, width):
    """Produce physical-page-independent inputs once on the caller's stream."""
    rows, budget = parents.shape
    slots = budget + 1
    init_state_columns = torch.empty((rows, slots), device=parents.device, dtype=torch.int64)
    conv_window_rows = torch.empty((rows * slots, width), device=parents.device, dtype=torch.int32)
    conv_prefix_source_rows = torch.empty((rows, width - 1), device=parents.device, dtype=torch.int32)
    _gdn_tree_topology_kernel[(rows,)](
        parents,
        num_nodes,
        depths,
        accepted,
        previous_path,
        sampled,
        init_state_columns,
        conv_window_rows,
        conv_prefix_source_rows,
        parents.stride(0),
        depths.stride(0),
        previous_path.stride(0),
        num_nodes.stride(0),
        accepted.stride(0),
        sampled.stride(0),
        rows,
        parents.stride(1),
        depths.stride(1),
        previous_path.stride(1),
        previous_path.shape[1],
        slots,
        width,
        triton.next_power_of_2(max(slots, width)),
        num_warps=1,
    )
    return init_state_columns, conv_window_rows, conv_prefix_source_rows
