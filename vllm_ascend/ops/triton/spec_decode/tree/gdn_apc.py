# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Gather-before-scatter canonicalization of private GDN tree state pages."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _copy_tree_pages(
    conv_ptr,
    state_ptr,
    pages_ptr,
    path_ptr,
    conv_tmp_ptr,
    state_tmp_ptr,
    conv_page_stride: tl.constexpr,
    conv_column_stride: tl.constexpr,
    conv_channel_stride: tl.constexpr,
    state_page_stride: tl.constexpr,
    state_head_stride: tl.constexpr,
    state_key_stride: tl.constexpr,
    state_value_stride: tl.constexpr,
    pages_row_stride: tl.constexpr,
    pages_node_stride: tl.constexpr,
    path_row_stride: tl.constexpr,
    path_node_stride: tl.constexpr,
    CONV_PAGES: tl.constexpr,
    STATE_PAGES: tl.constexpr,
    NODES: tl.constexpr,
    CHANNELS: tl.constexpr,
    STATE_ELEMENTS: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    PREFIX_COLUMNS: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    task = tl.program_id(1)
    row, slot = task // NODES, task % NODES
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    node = tl.load(path_ptr + row * path_row_stride + slot * path_node_stride)
    node = tl.minimum(tl.maximum(node, 0), NODES - 1)
    source = tl.load(pages_ptr + row * pages_row_stride + node * pages_node_stride).to(tl.int64)
    destination = tl.load(pages_ptr + row * pages_row_stride + slot * pages_node_stride).to(tl.int64)
    valid_state = (source >= 0) & (source < STATE_PAGES) & (destination >= 0) & (destination < STATE_PAGES)
    if (source != destination) & valid_state:
        head = offsets // (KEY_DIM * VALUE_DIM)
        key = offsets // VALUE_DIM % KEY_DIM
        value = offsets % VALUE_DIM
        tail = head * state_head_stride + key * state_key_stride + value * state_value_stride
        scratch = task.to(tl.int64) * STATE_ELEMENTS + offsets
        if GATHER:
            data = tl.load(state_ptr + source * state_page_stride + tail, offsets < STATE_ELEMENTS, other=0)
            tl.store(state_tmp_ptr + scratch, data, offsets < STATE_ELEMENTS)
        else:
            data = tl.load(state_tmp_ptr + scratch, offsets < STATE_ELEMENTS, other=0)
            tl.store(state_ptr + destination * state_page_stride + tail, data, offsets < STATE_ELEMENTS)

    # Only the leading tiles touch the much smaller convolution timeline.
    if (tl.program_id(0) * BLOCK_SIZE < CHANNELS) & (node != slot):
        root = tl.load(pages_ptr + row * pages_row_stride).to(tl.int64)
        valid_conv = (root >= 0) & (root < CONV_PAGES) & (offsets < CHANNELS)
        scratch = task.to(tl.int64) * CHANNELS + offsets
        if GATHER:
            source_offset = root * conv_page_stride + (PREFIX_COLUMNS + node) * conv_column_stride
            data = tl.load(conv_ptr + source_offset + offsets * conv_channel_stride, valid_conv, other=0)
            tl.store(conv_tmp_ptr + scratch, data, valid_conv)
        else:
            data = tl.load(conv_tmp_ptr + scratch, valid_conv, other=0)
            target_offset = root * conv_page_stride + (PREFIX_COLUMNS + slot) * conv_column_stride
            tl.store(conv_ptr + target_offset + offsets * conv_channel_stride, data, valid_conv)


def linearize_gdn_tree_batch_copy(conv, temporal, pages, path, width, dim_first):
    """Match tree_apc.linearize_gdn_tree_batch without PyTorch computation.

    Active pages must be privately writable and distinct within and across requests.
    All state and convolution sources are gathered before any writes. Identity
    copies are omitted; every other destination, including clamped unused path
    entries, has exactly the existing reference semantics. Only allocation,
    metadata checks and two Triton launches execute on the host.
    """
    if conv.ndim != 3 or temporal.ndim != 4 or pages.ndim != 2 or path.shape != pages.shape:
        raise ValueError(
            "Expected convolution [pages, window, channels] or CHW, state [pages, H, K, V], and BN indices"
        )
    if pages.shape[1] == 0 or width < 2 or any(size == 0 for size in temporal.shape[1:]):
        raise ValueError("Nonempty state and node axes and width >= 2 are required")
    if pages.dtype not in (torch.int32, torch.int64) or path.dtype not in (torch.int32, torch.int64):
        raise ValueError("Page and path indices must be int32 or int64")
    if temporal.dtype != torch.float32 or conv.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Expected FP32 recurrent state and BF16/FP16/FP32 convolution state")
    if any(tensor.device != temporal.device for tensor in (conv, pages, path)):
        raise ValueError("All tensors must share a device")
    if temporal.device.type not in ("npu", "privateuseone"):
        raise ValueError("GDN tree page copy requires an Ascend device")
    batch, nodes = pages.shape
    channels = conv.shape[1] if dim_first else conv.shape[2]
    window = conv.shape[2] if dim_first else conv.shape[1]
    if channels == 0 or width - 2 + nodes > window:
        raise ValueError("Convolution timeline is too short or has no channels")
    if batch == 0:
        return
    heads, key_dim, value_dim = temporal.shape[1:]
    elements = heads * key_dim * value_dim
    conv_tmp = torch.empty((batch, nodes, channels), dtype=conv.dtype, device=conv.device)
    state_tmp = torch.empty((batch, nodes, elements), dtype=temporal.dtype, device=temporal.device)
    block_size = 1024
    extent = elements if elements >= channels else channels
    grid = (triton.cdiv(extent, block_size), batch * nodes)
    arguments = (
        conv,
        temporal,
        pages,
        path,
        conv_tmp,
        state_tmp,
        conv.stride(0),
        conv.stride(2 if dim_first else 1),
        conv.stride(1 if dim_first else 2),
        *temporal.stride(),
        *pages.stride(),
        *path.stride(),
        conv.shape[0],
        temporal.shape[0],
        nodes,
        channels,
        elements,
        key_dim,
        value_dim,
        width - 2,
    )
    # Separate launches provide a global ordering boundary, including arbitrary
    # permutations whose destinations alias other nodes' sources.
    _copy_tree_pages[grid](*arguments, GATHER=True, BLOCK_SIZE=block_size)
    _copy_tree_pages[grid](*arguments, GATHER=False, BLOCK_SIZE=block_size)
