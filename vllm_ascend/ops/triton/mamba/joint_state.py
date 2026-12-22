# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@triton.jit
def _store_gdn_states(
    x,
    conv,
    snapshot,
    state,
    final,
    cu,
    offsets,
    dest,
    select,
    active,
    stride_x: tl.int64,
    stride_conv: tl.int64,
    stride_history,
    stride_snap: tl.int64,
    stride_state: tl.int64,
    stride_final: tl.int64,
    stride_active,
    stride_offsets,
    WIDTH: tl.constexpr,
    HISTORY: tl.constexpr,
    SIZE: tl.constexpr,
    NULL: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(1)
    tile = tl.program_id(0)
    index = tile * TILE + tl.arange(0, TILE)
    page = tl.load(active + row * stride_active).to(tl.int64)
    current = tl.load(final + row.to(tl.int64) * stride_final + index, mask=index < SIZE, other=0)
    tl.store(state + page * stride_state + index, current, mask=(page != NULL) & (index < SIZE))

    target = tl.load(dest + row).to(tl.int64)
    offset = tl.load(offsets + row * stride_offsets)
    live = (target != NULL) & (offset > 0)
    src = tl.load(select + row).to(tl.int64)
    saved = tl.load(snapshot + src * stride_snap + index, mask=live & (index < SIZE), other=0)
    tl.store(state + target * stride_state + index, saved, mask=live & (index < SIZE))

    if tile * TILE < WIDTH * HISTORY:
        history = index // WIDTH
        channel = index % WIDTH
        end = tl.load(cu + row) + offset
        valid = live & (offset >= HISTORY) & (history < HISTORY)
        raw = tl.load(x + (end - HISTORY + history).to(tl.int64) * stride_x + channel, mask=valid, other=0)
        tl.store(conv + target * stride_conv + history * stride_history + channel, raw, mask=valid)


def _dense_state_rows(tensor):
    # Pages can have padding between rows. Avoid creating a temporary NPU
    # view of row zero just to query its layout on every GDN layer.
    return tensor.is_contiguous() or tensor[0].is_contiguous()


def try_store_gdn_states(x, conv, snapshot, state, final, cu, checkpoint, select, active, history):
    # Restore inputs have already been gathered. The final and checkpoint
    # columns must be disjoint, as required by the scheduler's reservation.
    if active is None or final.device.type != "npu" or history <= 0 or history > 32:
        return False
    n = active.numel()
    if not (
        n
        and cu.numel() == n + 1
        and checkpoint.checkpoint_offsets.numel() == n
        and select is not None
        and select.numel() == n
        and state.dtype == torch.bfloat16
        and final.shape[0] == n
        and state.shape[1:] == final.shape[1:] == snapshot.shape[1:]
        and x.ndim == 2
        and x.stride(1) == 1
        and conv.ndim == 3
        and conv.stride(2) == 1
        and conv.shape[1] >= history
        and conv.shape[2] == x.shape[1]
        and _dense_state_rows(state)
        and _dense_state_rows(final)
        and _dense_state_rows(snapshot)
        and active.ndim == 1
        and cu.is_contiguous()
        and select.is_contiguous()
        and checkpoint.state_indices.numel() == n
        and checkpoint.state_indices.is_contiguous()
    ):
        return False
    size = final.numel() // n
    width = x.shape[1]
    tile = 4096
    _store_gdn_states[(triton.cdiv(max(size, width * history), tile), n)](
        x,
        conv,
        snapshot,
        state,
        final,
        cu,
        checkpoint.checkpoint_offsets,
        checkpoint.state_indices,
        select,
        active,
        x.stride(0),
        conv.stride(0),
        conv.stride(1),
        snapshot.stride(0),
        state.stride(0),
        final.stride(0),
        active.stride(0),
        checkpoint.checkpoint_offsets.stride(0),
        width,
        history,
        size,
        NULL_BLOCK_ID,
        tile,
    )
    return True


@triton.jit
def _pack_gdn_pages(
    desc,
    offsets,
    dest,
    active,
    restored,
    stride: tl.int64,
    pages,
    elements,
    active_stride,
    restore_stride,
    count,
    BLOCK: tl.constexpr,
):
    # GDN2 header (12 int32 words): marker, page stride (low, high),
    # page count, addressable elements, ABI tag and six reserved words.
    # Each sequence supplies offset, checkpoint page, active page and restore flag.
    lane = tl.arange(0, BLOCK)
    mask = lane < count
    tl.store(desc + lane, tl.full((BLOCK,), 0, tl.int32), mask=(lane >= 6) & (lane < 12))
    tl.store(desc, -2147483647 - 1)
    tl.store(desc + 1, stride)
    tl.store(desc + 2, 0)
    tl.store(desc + 3, pages)
    tl.store(desc + 4, elements)
    tl.store(desc + 5, 0x47444E32)
    base = desc + 12 + 4 * lane
    tl.store(base, tl.load(offsets + lane, mask, 0), mask)
    tl.store(base + 1, tl.load(dest + lane, mask, 0), mask)
    tl.store(base + 2, tl.load(active + lane * active_stride, mask, 0), mask)
    tl.store(base + 3, tl.load(restored + lane * restore_stride, mask, 0).to(tl.int32), mask)


@triton.jit
def _copy_checkpoint_history(
    x,
    conv,
    cu,
    offsets,
    dest,
    sx: tl.int64,
    sc: tl.int64,
    sh,
    pages,
    WIDTH: tl.constexpr,
    HIST: tl.constexpr,
    NULL: tl.constexpr,
    B: tl.constexpr,
):
    i, j = tl.program_id(0), tl.program_id(1)
    idx = i * B + tl.arange(0, B)
    dst = tl.load(dest + j).to(tl.int64)
    step = tl.load(offsets + j)
    end = tl.load(cu + j) + step
    mask = (
        (dst != NULL)
        & (dst >= 0)
        & (dst < pages)
        & (step >= HIST)
        & (step <= tl.load(cu + j + 1) - tl.load(cu + j))
        & (idx < WIDTH * HIST)
    )
    v = tl.load(x + (end - HIST + idx // WIDTH).to(tl.int64) * sx + idx % WIDTH, mask, 0)
    tl.store(conv + dst * sc + (idx // WIDTH) * sh + idx % WIDTH, v, mask)
