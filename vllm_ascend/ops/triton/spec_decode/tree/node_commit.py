# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish the accepted rows only. History and scratch never overlap."""

from vllm.triton_utils import tl, triton

BYTE_BLOCK = 512


@triton.jit
def commit_packed_scratch_rows_direct(
    Desc,
    Ancestors,
    Depths,
    Starts,
    Winners,
    Active,
    MAX_Q: tl.constexpr,
    FOLDED: tl.constexpr = False,
    CBLOCK: tl.constexpr = BYTE_BLOCK,
):
    """Copy accepted tree rows directly from A5 tail scratch pages to history pages.

    Each 12-word descriptor covers one ``(cache_plane, request)`` pair:
    ``[cache_base, row_stride, row_bytes, storage_bs, table_ptr, table_width,
       ratio, page_stride, req, scratch_page, lane_offset, qsl_req]``.
    """
    job = tl.program_id(0)
    d = Desc + job * 12
    req = tl.load(d + 8).to(tl.int64)
    if tl.load(Active + req) == 0:
        return
    cache_base = tl.load(d + 0).to(tl.pointer_type(tl.uint8))
    row_stride = tl.load(d + 1)
    row_bytes = tl.load(d + 2)
    rows = tl.load(d + 3)
    table = tl.load(d + 4).to(tl.pointer_type(tl.int32))
    width = tl.load(d + 5)
    ratio = tl.maximum(tl.load(d + 6), 1)
    page_stride = tl.load(d + 7)
    scratch_page = tl.load(d + 9)
    lane_offset = tl.load(d + 10)
    qsl_req = tl.load(d + 11)

    winner = tl.load(Winners + req).to(tl.int64)
    win_depth = tl.load(Depths + winner)
    lanes = tl.arange(0, CBLOCK)
    for depth in range(0, MAX_Q):
        if depth <= win_depth:
            chosen = tl.load(Ancestors + winner * MAX_Q + depth).to(tl.int64)
            if chosen >= 0:
                pos = tl.load(Starts + chosen).to(tl.int64) + depth
                if (pos + 1) % ratio == 0:
                    position = (pos + 1) // ratio - 1
                    col_of = position // rows
                    row_of = position % rows
                    if (col_of >= 0) & (col_of < width):
                        dst_page = tl.load(table + col_of).to(tl.int64)
                        if dst_page > 0:
                            local_u = chosen - qsl_req
                            src_row = lane_offset + local_u
                            src = cache_base + scratch_page * page_stride
                            dst = cache_base + dst_page * page_stride
                            if FOLDED:
                                # Native [8 * 64 key bytes | 8 * 4 scale bytes].
                                # Copying a whole folded group would publish siblings.
                                src += (src_row // 8) * row_stride
                                dst += (row_of // 8) * row_stride
                                offsets = tl.arange(0, 64)
                                scales = tl.arange(0, 4)
                                key = tl.load(src + (src_row % 8) * 64 + offsets)
                                sf = tl.load(src + 512 + (src_row % 8) * 4 + scales)
                                tl.store(dst + (row_of % 8) * 64 + offsets, key)
                                tl.store(dst + 512 + (row_of % 8) * 4 + scales, sf)
                            else:
                                src += src_row * row_stride
                                dst += row_of * row_stride
                                for begin in range(0, row_bytes, CBLOCK):
                                    offset = begin + lanes
                                    mask = offset < row_bytes
                                    value = tl.load(src + offset, mask, other=0)
                                    tl.store(dst + offset, value, mask)
