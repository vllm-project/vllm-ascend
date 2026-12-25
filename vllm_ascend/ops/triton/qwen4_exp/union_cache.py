# SPDX-License-Identifier: Apache-2.0
"""Materialize only QSA pages needed by this step's BF16 Union attention."""

import math
from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
    MXFP4_VALUES_PER_BYTE,
    resolve_qsa_kv_layout,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_RESTORE_INT8_ROWS = 64
# Marking a bounded request table avoids scanning every selected group on large batches.
_SPARSE_MARK_ELEMENT_THRESHOLD = 16384
_REQUEST_SUPERSET_PAGE_LIMIT = 4096
# Prefix-cached 128K prefill batches can schedule 16-32 requests whose logical
# page sums exceed 4096 while their shared prefix deduplicates to ~1K-3K
# physical pages inside `_mark_request_pages`.
_ACTIVE_SUPERSET_LOGICAL_PAGE_LIMIT = 32768

# Mark columns within one request, then compact across the full physical page pool.
_MARK_COLUMNS_PER_TILE = 64
_COMPACT_PAGES_PER_TILE = 256
# Split a page across programs to bound the live FP32 dequantization buffers.
_RESTORE_ROWS_PER_TILE = 32

# Paged K/V has a page axis and a token axis in NHD or HND order.
# Current rows are [token, head, channel].
_PAGED_KV_NDIM = 4
_CURRENT_KV_NDIM = 3


def _union_grid(tasks: int) -> tuple[int]:
    # Large batches can exceed Ascend's 65,535-program launch limit.
    return (min(tasks, _vector_core_count()),)


def _vector_core_count() -> int:
    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


def _pick_col_block(dim: int) -> int:
    for block in (256, 128, 64, 32):
        if dim >= block and dim % block == 0:
            return block
    return min(triton.next_power_of_2(dim), 256)


def _use_vectorized_sparse_mark() -> bool:
    """Use the vectorized sparse page marker only on A2/A3; keep A5 on Triton `_mark_pages`."""
    return not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8)


@triton.jit
def _mark_pages(
    indices,
    positions,
    lengths,
    requests,
    table,
    used,
    num_rows,
    index_stride,
    index_column_stride,
    table_stride,
    column_stride,
    num_requests,
    table_cols,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
):
    GROUPS_PER_PAGE: tl.constexpr = PAGE_SIZE // COMPRESS_RATIO
    for row in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        group_col = tl.arange(0, TILE)
        req = tl.load(requests + row)
        pos = tl.load(positions + row)
        valid_req = (req >= 0) & (req < num_requests) & (pos >= 0)
        safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1).to(tl.int64)
        length = tl.load(lengths + safe_req, valid_req, other=0)
        visible = tl.minimum(pos + 1, length)
        group = tl.load(indices + row * index_stride + group_col * index_column_stride, group_col < GROUPS, other=-1)
        page_col = group // GROUPS_PER_PAGE
        valid_col = valid_req & (group >= 0) & (group < visible // COMPRESS_RATIO) & (page_col < table_cols)
        safe_col = tl.minimum(tl.maximum(page_col, 0), table_cols - 1).to(tl.int64)
        page = tl.load(table + safe_req * table_stride + safe_col * column_stride, valid_col, other=-1)
        valid_page = valid_col & (page >= 0) & (page < num_pages)
        safe_page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
        tl.store(used + safe_page, 1, valid_page)
        tail_col = visible // PAGE_SIZE
        valid_tail = valid_req & (visible > 0) & (visible % COMPRESS_RATIO != 0) & (tail_col < table_cols)
        safe_tail_col = tl.minimum(tl.maximum(tail_col, 0), table_cols - 1).to(tl.int64)
        tail_page = tl.load(table + safe_req * table_stride + safe_tail_col * column_stride, valid_tail, other=-1)
        valid_tail_page = valid_tail & (tail_page >= 0) & (tail_page < num_pages)
        safe_tail_page = tl.minimum(tl.maximum(tail_page, 0), num_pages - 1).to(tl.int64)
        tl.store(used + safe_tail_page, 1, valid_tail_page)


@triton.jit
def _mark_request_pages(
    table, lengths, used, row_stride, col_stride, cols, num_pages, PAGE_SIZE: tl.constexpr, TILE: tl.constexpr
):
    req = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    length = tl.load(lengths + req)
    valid_col = (col < cols) & (col * PAGE_SIZE < length)
    safe_col = tl.minimum(col, cols - 1).to(tl.int64)
    page = tl.load(table + req * row_stride + safe_col * col_stride, valid_col, other=-1)
    valid_page = valid_col & (page >= 0) & (page < num_pages)
    safe_page = tl.minimum(tl.maximum(page, 0), num_pages - 1).to(tl.int64)
    tl.store(used + safe_page, 1, valid_page)


@triton.jit
def _decode_e8m0(byte):
    FP32_MANTISSA_BITS: tl.constexpr = 23
    E8M0_NAN: tl.constexpr = 255
    # E8M0 and FP32 share an exponent bias. Byte zero encodes 2**-127,
    # which is subnormal in FP32 and cannot be decoded by shifting alone.
    E8M0_MIN_SCALE: tl.constexpr = 5.877471754111438e-39
    exponent = byte.to(tl.uint32)
    value = (exponent << FP32_MANTISSA_BITS).to(tl.float32, bitcast=True)
    return tl.where(exponent == E8M0_NAN, float("nan"), tl.where(exponent == 0, E8M0_MIN_SCALE, value))


@triton.jit
def _align_e2m1_to_fp16(packed, BIT_OFFSET: tl.constexpr):
    # Align the sign and magnitude separately, retaining the encoded exponent.
    E2M1_SIGN_BIT: tl.constexpr = 3
    E2M1_MANTISSA_BITS: tl.constexpr = 1
    FP16_SIGN_BIT: tl.constexpr = 15
    FP16_MANTISSA_BITS: tl.constexpr = 10
    SIGN_MASK: tl.constexpr = 1 << (BIT_OFFSET + E2M1_SIGN_BIT)
    MAGNITUDE_MASK: tl.constexpr = ((1 << E2M1_SIGN_BIT) - 1) << BIT_OFFSET
    SIGN_SHIFT: tl.constexpr = FP16_SIGN_BIT - E2M1_SIGN_BIT - BIT_OFFSET
    MAGNITUDE_SHIFT: tl.constexpr = FP16_MANTISSA_BITS - E2M1_MANTISSA_BITS - BIT_OFFSET
    bits = ((packed & MAGNITUDE_MASK) << MAGNITUDE_SHIFT) | ((packed & SIGN_MASK) << SIGN_SHIFT)
    return bits.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def _decode_e2m1(byte, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Apply the bias correction after the join. This also preserves signed zero and +/-0.5.
    E2M1_BITS: tl.constexpr = 4
    E2M1_EXPONENT_BIAS: tl.constexpr = 1
    FP16_EXPONENT_BIAS: tl.constexpr = 15
    BIAS_CORRECTION: tl.constexpr = 1 << (FP16_EXPONENT_BIAS - E2M1_EXPONENT_BIAS)
    packed = byte.to(tl.uint16)
    low = _align_e2m1_to_fp16(packed, 0)
    high = _align_e2m1_to_fp16(packed, E2M1_BITS)
    return tl.join(low, high).reshape(ROWS, WIDTH).to(tl.float32) * BIAS_CORRECTION


@triton.jit(do_not_specialize=("source_pages", "output_pages", "num_tasks"))
def _restore_pages(
    pages,
    restore_indices,
    k,
    v,
    ks,
    vs,
    out_k,
    out_v,
    source_pages,
    output_pages,
    num_tasks,
    PAGE_SIZE: tl.constexpr,
    SCALE_GROUP_SIZE: tl.constexpr,
    K_PAGE_STRIDE: tl.constexpr,
    V_PAGE_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HND: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    CHANNELS_PER_BYTE: tl.constexpr,
    V_COPIES_PER_CHANNEL: tl.constexpr,
):
    TILES_PER_PAGE: tl.constexpr = PAGE_SIZE // ROWS
    E8M0_UNIT_SCALE: tl.constexpr = 127
    K_GROUPS: tl.constexpr = DIM // SCALE_GROUP_SIZE
    TILE_GROUPS: tl.constexpr = WIDTH // SCALE_GROUP_SIZE
    # K and V have equal scale-plane sizes. Each V group repeats its per-channel scale.
    V_GROUPS_PER_PAGE: tl.constexpr = PAGE_SIZE // (SCALE_GROUP_SIZE * V_COPIES_PER_CHANNEL)
    for task in range(tl.program_id(0), num_tasks, tl.num_programs(0)):
        head = task % HEADS
        tile = task // HEADS
        dst_page = tile // TILES_PER_PAGE
        if restore_indices is not None:
            dst_page = tl.load(restore_indices + dst_page)
        valid = (dst_page >= 0) & (dst_page < output_pages)
        src_page = tl.load(pages + dst_page, valid, other=-1).to(tl.int64)
        # A padded entry must not skip the rest of this program's tiles.
        if (src_page >= 0) & (src_page < source_pages):
            row = tile % TILES_PER_PAGE * ROWS + tl.arange(0, ROWS)
            col = tl.arange(0, WIDTH)
            index = head * PAGE_SIZE + row if HND else row * HEADS + head
            src_row = src_page * PAGE_SIZE * HEADS + index
            # Read each payload byte once. MXFP4 carries two channels per byte.
            byte_col = tl.arange(0, WIDTH // CHANNELS_PER_BYTE)
            offset = index[:, None] * (DIM // CHANNELS_PER_BYTE) + byte_col[None, :]
            byte_mask = byte_col[None, :] < DIM // CHANNELS_PER_BYTE
            key_bytes = tl.load(k + src_page * K_PAGE_STRIDE + offset, byte_mask, other=0)
            value_bytes = tl.load(v + src_page * V_PAGE_STRIDE + offset, byte_mask, other=0)
            if CHANNELS_PER_BYTE > 1:
                key = _decode_e2m1(key_bytes, ROWS, WIDTH)
                value = _decode_e2m1(value_bytes, ROWS, WIDTH)
            else:
                key = key_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                value = value_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            group = tl.arange(0, TILE_GROUPS)
            key_scale = _decode_e8m0(
                tl.load(
                    ks + src_row[:, None] * K_GROUPS + group[None, :], group[None, :] < K_GROUPS, other=E8M0_UNIT_SCALE
                )
            )
            key = (key.reshape(ROWS, TILE_GROUPS, SCALE_GROUP_SIZE) * key_scale[:, :, None]).reshape(ROWS, WIDTH)
            # GBSA repeats the same static V scale in both half-pages and twice per channel.
            # Read the first copy from the first half-page.
            v_head = head * V_GROUPS_PER_PAGE if HND else head
            scale_offset = (src_page * HEADS * V_GROUPS_PER_PAGE + v_head) * DIM * V_COPIES_PER_CHANNEL
            value_scale = _decode_e8m0(
                tl.load(vs + scale_offset + col * V_COPIES_PER_CHANNEL, col < DIM, other=E8M0_UNIT_SCALE)
            )
            dst = (dst_page.to(tl.int64) * PAGE_SIZE * HEADS + index[:, None]) * DIM + col[None, :]
            mask = col[None, :] < DIM
            tl.store(out_k + dst, key, mask)
            tl.store(out_v + dst, value * value_scale[None, :], mask)


@dataclass(frozen=True)
class _RestoreLayout:
    heads: int
    hnd: bool
    dim: int
    k_stride: int
    v_stride: int
    dtype: torch.dtype


class _UnionRestore(AscendTritonJitKernel[_RestoreLayout]):
    kernel = _restore_pages

    def get_warmup_keys(self, layer, dtype: torch.dtype) -> list[_RestoreLayout]:
        # The page pitch is known only after the runner binds the shared cache.
        k, v = layer.kv_cache[:2]
        heads, layout = resolve_qsa_kv_layout(k)
        return [_RestoreLayout(heads, layout == "PA_BNBD", layer.head_dim, k.stride(0), v.stride(0), dtype)]

    def warmup_inputs(self, key: _RestoreLayout) -> dict:
        # C4 producer warmup has no historical rows. Compile the indexed signature
        # without reading any KV data or allocating a second page pool.
        byte = TritonWarmupTensor(torch.uint8)
        out = TritonWarmupTensor(key.dtype)
        return dict(
            pages=TritonWarmupTensor(torch.int64),
            indices=TritonWarmupTensor(torch.int32),
            k=TritonWarmupTensor(torch.uint8, strides=(key.k_stride,)),
            v=TritonWarmupTensor(torch.uint8, strides=(key.v_stride,)),
            ks=byte,
            vs=byte,
            out_k=out,
            out_v=out,
            heads=key.heads,
            hnd=key.hnd,
            dim=key.dim,
            fp4=True,
        )

    def __call__(self, pages, indices, k, v, ks, vs, out_k, out_v, heads, hnd, dim, fp4):
        num_pages = math.prod(pages.shape)
        count = num_pages if indices is None else math.prod(indices.shape)
        tasks = count * (GBSA_PAGE_SIZE // _RESTORE_ROWS_PER_TILE) * heads
        args = (pages, indices, k, v, ks, vs, out_k, out_v, k.shape[0], num_pages, tasks)
        meta = dict(
            PAGE_SIZE=GBSA_PAGE_SIZE,
            SCALE_GROUP_SIZE=MX_GROUP_SIZE,
            K_PAGE_STRIDE=k.stride(0),
            V_PAGE_STRIDE=v.stride(0),
            HEADS=heads,
            HND=hnd,
            DIM=dim,
            WIDTH=triton.next_power_of_2(dim),
            ROWS=_RESTORE_ROWS_PER_TILE,
            CHANNELS_PER_BYTE=MXFP4_VALUES_PER_BYTE if fp4 else 1,
            V_COPIES_PER_CHANNEL=MX_SCALE_PACK_SIZE,
        )
        grid = _union_grid(tasks)
        if self._warming:
            self.kernel.warmup(*args, grid=grid, **meta)
        else:
            self.kernel[grid](*args, **meta)


union_restore = _UnionRestore()


@triton.jit(
    do_not_specialize=(
        "kr",
        "vr",
        "kh",
        "vh",
        "num_rows",
        "max_dest",
    )
)
def _scatter_current(
    destinations,
    k,
    v,
    out_k,
    out_v,
    kr,
    vr,
    kh,
    vh,
    kc,
    vc,
    num_rows,
    max_dest,
    HEADS: tl.constexpr,
    HND: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    COL_BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
):
    col_tiles: tl.constexpr = (DIM + COL_BLOCK - 1) // COL_BLOCK
    col_arange = tl.arange(0, COL_BLOCK)
    total = num_rows * HEADS
    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        head = idx % HEADS
        row = idx // HEADS
        slot = tl.load(destinations + row).to(tl.int64)
        if (slot >= 0) & (slot < max_dest):
            dest = (slot // PAGE_SIZE * HEADS + head) * PAGE_SIZE + slot % PAGE_SIZE if HND else slot * HEADS + head
            d_base = dest * DIM
            rk_base = row.to(tl.int64) * kr + head * kh
            rv_base = row.to(tl.int64) * vr + head * vh
            for ct in range(col_tiles):
                cols = ct * COL_BLOCK + col_arange
                if EVEN_DIM:
                    tl.store(out_k + d_base + cols, tl.load(k + rk_base + cols * kc))
                    tl.store(out_v + d_base + cols, tl.load(v + rv_base + cols * vc))
                else:
                    cmask = cols < DIM
                    tl.store(out_k + d_base + cols, tl.load(k + rk_base + cols * kc, mask=cmask, other=0), mask=cmask)
                    tl.store(out_v + d_base + cols, tl.load(v + rv_base + cols * vc, mask=cmask, other=0), mask=cmask)


@triton.jit
def _restore_c8_tile(k, v, ks, vs, out_k, out_v, live=None, write=None):
    # Keep the product in FP32 until the final BF16 store, as in Union prefill.
    key = tl.load(k).to(tl.float32) * ks
    if live is not None:
        key = tl.where(live, key, 0.0)
    tl.store(out_k, key.to(tl.bfloat16), mask=write)
    value = tl.load(v).to(tl.float32) * tl.load(vs)[None, :]
    if live is not None:
        value = tl.where(live, value, 0.0)
    tl.store(out_v, value.to(tl.bfloat16), mask=write)


@triton.jit(do_not_specialize=("n", "pages", "page_stride", "scale_stride"))
def _gather_qsa_rows(
    slots,
    valid,
    k,
    v,
    ks,
    vs,
    out_k,
    out_v,
    n,
    pages,
    page_stride,
    scale_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    HND: tl.constexpr,
    C8: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, DIM)
    for tile in range(tl.program_id(0), tl.cdiv(n, ROWS) * HEADS, tl.num_programs(0)):
        head = tile % HEADS
        row = (tile // HEADS) * ROWS + tl.arange(0, ROWS)
        slot = tl.load(slots + row, row < n, other=0).to(tl.int64)
        live = tl.load(valid + row, row < n, other=0).to(tl.int1) & (slot >= 0) & (slot < pages.to(tl.int64) * PAGE)
        slot = tl.where(live, slot, 0)
        page, token = slot // PAGE, slot % PAGE
        inner = head * PAGE + token if HND else token * HEADS + head
        src = (page * page_stride + inner * DIM)[:, None] + cols[None, :]
        dst = ((row.to(tl.int64) * HEADS + head) * DIM)[:, None] + cols[None, :]
        if C8:
            scale = tl.load(ks + page * scale_stride + head * PAGE + token)[:, None]
            _restore_c8_tile(
                k + src,
                v + src,
                scale,
                vs + head * DIM + cols,
                out_k + dst,
                out_v + dst,
                live[:, None],
                (row < n)[:, None],
            )
        else:
            tl.store(out_k + dst, tl.load(k + src, live[:, None], other=0), (row < n)[:, None])
            tl.store(out_v + dst, tl.load(v + src, live[:, None], other=0), (row < n)[:, None])


def gather_qsa_rows(attn, slots, valid):
    """Read sparse QSA slots directly into dense BF16 rows, or decline unsupported strides."""
    from vllm_ascend.models.qwen4_exp.c8_formats import qsa_row_scales

    k_scale, v_scale = qsa_row_scales(attn)
    k, v = attn.kv_cache[:2]
    heads, layout = resolve_qsa_kv_layout(k)
    pages, dim = k.shape[0], k.shape[-1]
    if (
        not pages
        or dim != 256
        or k.stride() != v.stride()
        or not k[0].is_contiguous()
        or not slots.is_contiguous()
        or not valid.is_contiguous()
        or slots.shape != valid.shape
        or valid.dtype != torch.bool
        or slots.dtype not in (torch.int32, torch.int64)
    ):
        return None
    if k_scale is not None and (
        not k_scale[0].is_contiguous() or not v_scale.is_contiguous() or v_scale.dtype != torch.float32
    ):
        return None
    if any(t.device != k.device for t in (v, slots, valid, k_scale, v_scale) if t is not None):
        raise ValueError("QSA gather tensors must be on the same device.")
    out_k = k.new_empty((*slots.shape, heads, dim), dtype=torch.bfloat16)
    out_v = torch.empty_like(out_k)
    rows = 8
    if slots.numel():
        _gather_qsa_rows[_union_grid(triton.cdiv(slots.numel(), rows) * heads)](
            slots,
            valid,
            k,
            v,
            k_scale,
            v_scale,
            out_k,
            out_v,
            slots.numel(),
            pages,
            k.stride(0),
            k_scale.stride(0) if k_scale is not None else 0,
            HEADS=heads,
            DIM=dim,
            PAGE=GBSA_PAGE_SIZE,
            HND=layout == "PA_BNBD",
            C8=k_scale is not None,
            ROWS=rows,
        )
    return out_k, out_v


@triton.jit(
    do_not_specialize=(
        "k_page_stride",
        "v_page_stride",
        "ks_page_stride",
        "ks_head_stride",
        "total_tiles",
        "num_out_pages",
    )
)
def _restore_int8_pages(
    pages,
    restore_indices,
    k,
    v,
    ks,
    vs,
    out_k,
    out_v,
    k_page_stride,
    v_page_stride,
    ks_page_stride,
    ks_head_stride,
    total_tiles,
    num_out_pages,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    COL_BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
    HND: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    USE_RESTORE_INDICES: tl.constexpr,
):
    tiles_per_page: tl.constexpr = PAGE_SIZE // ROWS
    col_tiles: tl.constexpr = (DIM + COL_BLOCK - 1) // COL_BLOCK
    row_offs = tl.arange(0, ROWS)
    col_arange = tl.arange(0, COL_BLOCK)
    row_stride: tl.constexpr = DIM if HND else HEADS * DIM
    head_stride: tl.constexpr = PAGE_SIZE * DIM if HND else DIM

    for tile in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        head = tile % HEADS
        page_tile = tile // HEADS
        dest_slot = page_tile // tiles_per_page
        dest_page = tl.load(restore_indices + dest_slot).to(tl.int64) if USE_RESTORE_INDICES else dest_slot.to(tl.int64)
        if (dest_page >= 0) & (dest_page < num_out_pages):
            src_page = tl.load(pages + dest_page).to(tl.int64)
            if src_page >= 0:
                row_start = (page_tile % tiles_per_page) * ROWS
                rows = row_start + row_offs
                k_scale = tl.load(ks + src_page * ks_page_stride + head * ks_head_stride + rows)[:, None]
                offset = row_start * row_stride + head * head_stride
                k_tile_base = src_page * k_page_stride + offset
                v_tile_base = src_page * v_page_stride + offset
                dest_base = dest_page * PAGE_SIZE * HEADS * DIM + offset

                for ct in range(col_tiles):
                    cols = ct * COL_BLOCK + col_arange
                    offs_2d = row_offs[:, None] * row_stride + cols[None, :]
                    if EVEN_DIM:
                        _restore_c8_tile(
                            k + k_tile_base + offs_2d,
                            v + v_tile_base + offs_2d,
                            k_scale,
                            vs + head * DIM + cols,
                            out_k + dest_base + offs_2d,
                            out_v + dest_base + offs_2d,
                        )
                    else:
                        cmask = cols < DIM
                        mask_2d = cmask[None, :]
                        kc = tl.load(k + k_tile_base + offs_2d, mask=mask_2d, other=0).to(tl.float32)
                        tl.store(out_k + dest_base + offs_2d, (kc * k_scale).to(tl.bfloat16), mask=mask_2d)
                        vs_row = tl.load(vs + head * DIM + cols, mask=cmask, other=0.0)[None, :]
                        vc = tl.load(v + v_tile_base + offs_2d, mask=mask_2d, other=0).to(tl.float32)
                        tl.store(out_v + dest_base + offs_2d, (vc * vs_row).to(tl.bfloat16), mask=mask_2d)


def _mark_pages_vectorized(
    indices: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    used: torch.Tensor,
    groups: int,
    num_pages: int,
) -> None:
    """Vectorized sparse page marking fallback avoiding scalar Triton GM scatters."""
    num_requests, table_cols = table.shape
    req = requests.long()
    valid_req = (req >= 0) & (req < num_requests) & (positions >= 0)
    safe_req = req.clamp(0, num_requests - 1)
    length = lengths.index_select(0, safe_req)
    visible = torch.where(valid_req, torch.minimum(positions + 1, length), 0)

    flat_table = table.contiguous().reshape(-1)
    used_pad = torch.zeros(num_pages + 1, dtype=torch.int32, device=table.device)

    grp = indices[:, :groups]
    page_col = grp >> 5
    valid_col = (grp >= 0) & (grp < (visible >> 2).unsqueeze(1)) & (page_col < table_cols)
    safe_col = page_col.clamp(0, table_cols - 1).long()
    page = flat_table.index_select(0, (safe_req.unsqueeze(1) * table_cols + safe_col).reshape(-1))
    valid_page = valid_col.reshape(-1) & (page >= 0) & (page < num_pages)
    used_pad.index_fill_(0, torch.where(valid_page, page.long(), num_pages), 1)

    tail_col = visible >> 7
    valid_tail = valid_req & (visible > 0) & ((visible & 3) != 0) & (tail_col < table_cols)
    safe_tail_col = tail_col.clamp(0, table_cols - 1).long()
    tail_page = flat_table.index_select(0, safe_req * table_cols + safe_tail_col)
    valid_tail_page = valid_tail & (tail_page >= 0) & (tail_page < num_pages)
    used_pad.index_fill_(0, torch.where(valid_tail_page, tail_page.long(), num_pages), 1)
    used.copy_(used_pad[:num_pages])


def uses_request_superset_pages(
    indices: torch.Tensor,
    table: torch.Tensor,
    request_page_limit: int = 0,
    *,
    superset_page_budget_ok: bool = False,
) -> bool:
    """Return whether union page marking ignores per-layer sparse indices."""
    groups = indices.shape[1] - GBSA_RESIDUAL_TOKENS
    return bool(request_page_limit) or (
        indices.shape[0] * groups >= _SPARSE_MARK_ELEMENT_THRESHOLD
        and (superset_page_budget_ok or 0 < table.shape[0] * table.shape[1] <= _REQUEST_SUPERSET_PAGE_LIMIT)
    )


def _request_page_mask(num_pages, table, lengths, cols):
    used = torch.zeros(num_pages, dtype=torch.int32, device=table.device)
    if table.shape[0] and cols:
        _mark_request_pages[(table.shape[0], triton.cdiv(cols, _MARK_COLUMNS_PER_TILE))](
            table,
            lengths.contiguous(),
            used,
            table.stride(0),
            table.stride(1),
            cols,
            num_pages,
            PAGE_SIZE=GBSA_PAGE_SIZE,
            TILE=_MARK_COLUMNS_PER_TILE,
        )
    return used


@triton.jit
def _compact_pages(mapping, history_rank, pages, restore_indices, count, TILE: tl.constexpr):
    physical = tl.program_id(0) * TILE + tl.arange(0, TILE)
    compact = tl.load(mapping + physical, physical < count, other=-1)
    rank = tl.load(history_rank + physical, physical < count, other=-1)
    tl.store(pages + tl.maximum(compact, 0), physical, compact >= 0)
    if restore_indices is not None:
        tl.store(restore_indices + tl.maximum(rank, 0), compact, rank >= 0)


def prepare_union_pages(
    num_pages,
    slots,
    indices,
    positions,
    lengths,
    requests,
    table,
    request_page_limit,
    *,
    history_lengths=None,
    active_table_cols: int = 0,
    superset_page_budget_ok: bool = False,
):
    if num_pages <= 0:
        raise ValueError("Union page pool must be nonempty")
    groups = indices.shape[1] - GBSA_RESIDUAL_TOKENS
    use_request_superset = uses_request_superset_pages(
        indices,
        table,
        request_page_limit,
        superset_page_budget_ok=superset_page_budget_ok,
    )
    if use_request_superset:
        cols = min(request_page_limit, table.shape[1]) if request_page_limit else table.shape[1]
        if active_table_cols > 0:
            cols = min(cols, active_table_cols)
        used = _request_page_mask(num_pages, table, lengths, cols)
    else:
        used = torch.zeros(num_pages, dtype=torch.int32, device=table.device)
        if indices.shape[0] > 0 and table.shape[0] > 0 and table.shape[1] > 0 and groups > 0:
            if indices.shape[0] * groups >= _SPARSE_MARK_ELEMENT_THRESHOLD and _use_vectorized_sparse_mark():
                _mark_pages_vectorized(
                    indices,
                    positions.contiguous(),
                    lengths.contiguous(),
                    requests.contiguous(),
                    table,
                    used,
                    groups,
                    num_pages,
                )
            else:
                _mark_pages[_union_grid(indices.shape[0])](
                    indices,
                    positions.contiguous(),
                    lengths.contiguous(),
                    requests.contiguous(),
                    table,
                    used,
                    indices.shape[0],
                    indices.stride(0),
                    indices.stride(1),
                    table.stride(0),
                    table.stride(1),
                    table.shape[0],
                    table.shape[1],
                    num_pages,
                    PAGE_SIZE=GBSA_PAGE_SIZE,
                    COMPRESS_RATIO=GBSA_COMPRESS_RATIO,
                    GROUPS=groups,
                    TILE=triton.next_power_of_2(groups),
                )
    page_map = torch.where(used.bool(), used.cumsum(0, dtype=torch.int32) - 1, -1)
    if history_lengths is None:
        pages = torch.nonzero(used).flatten()
        restore_indices = None
    else:
        # Shared pages need restoration if any request reads their history.
        # Read both counts together once per layout to size the BF16 workspace
        # and the restore launch independently of the logical page count.
        cols = min(active_table_cols, table.shape[1]) if active_table_cols else table.shape[1]
        history = _request_page_mask(num_pages, table, history_lengths, cols) & used
        history_rank = torch.where(history.bool(), history.cumsum(0, dtype=torch.int32) - 1, -1)
        count, restore_count = torch.stack((used.sum(), history.sum())).tolist()
        pages = torch.empty(count, dtype=torch.int64, device=table.device)
        restore_indices = torch.empty(restore_count, dtype=torch.int32, device=table.device)
        if count:
            _compact_pages[(triton.cdiv(num_pages, _COMPACT_PAGES_PER_TILE),)](
                page_map,
                history_rank,
                pages,
                restore_indices if restore_count else None,
                num_pages,
                TILE=_COMPACT_PAGES_PER_TILE,
            )
    return pages, compact_current_destinations(num_pages, slots, page_map), page_map, restore_indices


def compact_current_destinations(num_pages, slots, page_map):
    slot = slots.reshape(-1).long()
    valid_slot = (slot >= 0) & (slot < num_pages * GBSA_PAGE_SIZE)
    page = page_map[(slot // GBSA_PAGE_SIZE).clamp(0, num_pages - 1)].long()
    return torch.where(valid_slot & (page >= 0), page * GBSA_PAGE_SIZE + slot.remainder(GBSA_PAGE_SIZE), -1)


def materialize_prepared_pages(cache, current_kv, pages, destinations, *, v_scale=None, restore_indices=None):
    """Restore selected MXFP4, MXFP8 or INT8 pages to BF16 and overlay fresh rows."""
    if cache[0].dtype == torch.int8:
        return materialize_int8_union_pages(
            cache,
            current_kv,
            pages,
            destinations,
            v_scale=v_scale,
            restore_indices=restore_indices,
        )
    k, v, ks, vs = cache
    current_k, current_v = current_kv
    if k.ndim != _PAGED_KV_NDIM or current_k.ndim != _CURRENT_KV_NDIM or current_v.ndim != _CURRENT_KV_NDIM:
        raise ValueError("QSA Union requires paged K/V and token-major current rows")
    if current_k.shape[0] < destinations.numel() or current_v.shape[0] < destinations.numel():
        raise ValueError("QSA Union requires a current K/V row for every destination")
    n = pages.numel()
    heads, layout = resolve_qsa_kv_layout(k)
    is_hnd = layout == "PA_BNBD"
    dim = current_k.shape[-1]
    # A raw-byte MXFP8 page still has one byte per channel.
    fp4 = k.dtype == torch.uint8 and k.shape[-1] * MXFP4_VALUES_PER_BYTE == dim
    if (
        not heads
        or not dim
        or dim % MX_GROUP_SIZE
        or current_k.shape[-2] != heads
        or current_v.shape[-2:] != (heads, dim)
        or k.shape != v.shape
        or (not fp4 and k.shape[-1] != dim)
    ):
        raise ValueError("QSA Union cache shape does not match current KV heads and dimension")
    # K and V may have different page pitches. Within each page the restore
    # kernel uses dense offsets. Scale planes may have flattened singleton axes.
    if any(t.element_size() != 1 or not t[:1].is_contiguous() for t in (k, v)):
        raise ValueError("QSA Union requires byte-sized K/V with contiguous page contents")
    scale_bytes = k.shape[0] * GBSA_PAGE_SIZE * heads * (dim // MX_GROUP_SIZE)
    if any(t.dtype != torch.uint8 or t.numel() != scale_bytes or not t.is_contiguous() for t in (ks, vs)):
        raise ValueError("QSA Union requires contiguous K/V scale bytes covering the physical pool")
    shape = (max(n, 1), *k.shape[1:-1], dim)
    if n:
        out_k = current_k.new_empty(shape)
        out_v = current_v.new_empty(shape)
        if restore_indices is None or restore_indices.numel():
            union_restore(
                pages.contiguous(),
                restore_indices.contiguous() if restore_indices is not None else None,
                k.view(torch.uint8),
                v.view(torch.uint8),
                ks,
                vs,
                out_k,
                out_v,
                heads,
                is_hnd,
                dim,
                fp4,
            )
        rows = destinations.numel()
        if rows:
            width = triton.next_power_of_2(dim)
            _scatter_current[_union_grid(rows * heads)](
                destinations.contiguous(),
                current_k,
                current_v,
                out_k,
                out_v,
                current_k.stride(0),
                current_v.stride(0),
                current_k.stride(1),
                current_v.stride(1),
                current_k.stride(-1),
                current_v.stride(-1),
                rows,
                n * GBSA_PAGE_SIZE,
                HEADS=heads,
                HND=is_hnd,
                PAGE_SIZE=GBSA_PAGE_SIZE,
                DIM=dim,
                COL_BLOCK=width,
                EVEN_DIM=dim == width,
            )
    else:
        out_k = current_k.new_zeros(shape)
        out_v = current_v.new_zeros(shape)
    return out_k, out_v


def materialize_int8_union_pages(cache, current_kv, pages, destinations, v_scale=None, *, restore_indices=None):
    """Dequantize selected A2/A3 INT8 history pages to BF16 and overlay fresh BF16 rows."""
    if len(cache) != 3 or cache[0].dtype != torch.int8 or v_scale is None:
        raise ValueError("INT8 Union page materialization requires (K, V, K_scales) INT8 cache and per-channel v_scale")
    k, v, k_scales = cache
    if k_scales.ndim == 4 and k_scales.shape[-1] == 1:
        k_scales = k_scales.squeeze(-1)
    current_k, current_v = current_kv
    heads, layout = resolve_qsa_kv_layout(k)
    hnd = layout == "PA_BNBD"
    page_size, dim = GBSA_PAGE_SIZE, k.shape[-1]
    num_pages = pages.numel()
    shape = (max(num_pages, 1), *k.shape[1:])
    if not num_pages:
        return current_k.new_zeros(shape), current_v.new_zeros(shape)

    fresh_rows = min(destinations.numel(), current_k.shape[0], current_v.shape[0])

    if not k[0].is_contiguous():
        k = k.contiguous()
    if not v[0].is_contiguous():
        v = v.contiguous()
    if k_scales.stride(-1) != 1:
        k_scales = k_scales.contiguous()
    if v_scale.stride(-1) != 1 or v_scale.stride(0) != dim:
        v_scale = v_scale.contiguous()

    if restore_indices is not None:
        out_k, out_v = current_k.new_zeros(shape), current_v.new_zeros(shape)
    else:
        out_k, out_v = current_k.new_empty(shape), current_v.new_empty(shape)
    rows = min(_RESTORE_INT8_ROWS, page_size)
    restore_count = num_pages if restore_indices is None else restore_indices.numel()
    cores = _vector_core_count()
    col_block = _pick_col_block(dim)
    even_dim = dim % col_block == 0
    if restore_count:
        total_tiles = restore_count * heads * (page_size // rows)
        _restore_int8_pages[(min(total_tiles, cores),)](
            pages,
            restore_indices if restore_indices is not None else pages,
            k,
            v,
            k_scales,
            v_scale,
            out_k,
            out_v,
            k.stride(0),
            v.stride(0),
            k_scales.stride(0),
            k_scales.stride(1),
            total_tiles,
            num_pages,
            HEADS=heads,
            DIM=dim,
            COL_BLOCK=col_block,
            EVEN_DIM=even_dim,
            PAGE_SIZE=page_size,
            ROWS=rows,
            HND=hnd,
            USE_RESTORE_INDICES=restore_indices is not None,
        )
    if fresh_rows:
        _scatter_current[(min(fresh_rows * heads, cores),)](
            destinations,
            current_k,
            current_v,
            out_k,
            out_v,
            current_k.stride(0),
            current_v.stride(0),
            current_k.stride(1),
            current_v.stride(1),
            current_k.stride(-1),
            current_v.stride(-1),
            fresh_rows,
            num_pages * page_size,
            HEADS=heads,
            HND=hnd,
            PAGE_SIZE=page_size,
            DIM=dim,
            COL_BLOCK=col_block,
            EVEN_DIM=even_dim,
        )
    return out_k, out_v
