/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gather_row_impl.h
 * \brief Shared layout and address helpers for the decode HostTask gather.
 *
 * Shared by the decode HostTask work builder and its CPU test wrapper. Keep this
 * file free of CANN, torch and platform includes.
 */

#ifndef GATHER_ROW_IMPL_H
#define GATHER_ROW_IMPL_H

#include <cstdint>

namespace vllm_ascend {
namespace gather_row {

// Host-side layout of the two caches plus the destination swizzle. Every field
// is validated once by ValidateLayout.
struct Layout {
    int64_t rows;
    int64_t top_k;
    int64_t host_rows;
    int64_t hot_rows;
    int64_t row_bytes;
    int64_t hot_block;
    int64_t hot_stride_bytes;
    int64_t attention_block;
    int64_t hot_bytes;
};

// Returns the log2 of hot_block, or -1 when it is not a power of two. The shift
// form replaces the per-column division with a shift/mask pair.
inline int BlockShift(int64_t hot_block)
{
    if (hot_block <= 0 || (hot_block & (hot_block - 1)) != 0) {
        return -1;
    }
    int shift = 0;
    while ((int64_t{1} << shift) < hot_block) {
        ++shift;
    }
    return shift;
}

// Byte offset of `slot` inside the cache, using the walk's block shift.
inline int64_t SlotBytesAt(const Layout &layout, int block_shift, int64_t slot)
{
    if (block_shift >= 0) {
        return (slot >> block_shift) * layout.hot_stride_bytes +
               (slot & ((int64_t{1} << block_shift) - 1)) * layout.row_bytes;
    }
    return slot / layout.hot_block * layout.hot_stride_bytes +
           slot % layout.hot_block * layout.row_bytes;
}

// Smallest hot buffer that can serve every valid destination slot.
inline int64_t RequiredHotBytes(const Layout &layout)
{
    const int64_t last = layout.hot_rows - 1;
    const int64_t blocks = last / layout.hot_block;
    const int64_t in_block = last % layout.hot_block;
    return blocks * layout.hot_stride_bytes + (in_block + 1) * layout.row_bytes;
}

// Bytes of cache order covered by slots [dst_begin, dst_begin + stage_rows):
// exactly the span one DMA moves for a decode segment.
inline int64_t StageSpanBytes(const Layout &layout, int block_shift, int64_t dst_begin, int64_t stage_rows)
{
    return SlotBytesAt(layout, block_shift, dst_begin + stage_rows - 1) + layout.row_bytes -
           SlotBytesAt(layout, block_shift, dst_begin);
}

// Returns nullptr when the layout geometry is usable, otherwise a static
// message.
inline const char *ValidateGeometry(const Layout &layout)
{
    if (layout.rows < 0) {
        return "gather_row: rows must not be negative";
    }
    if (layout.top_k <= 0 || layout.host_rows <= 0 || layout.hot_rows <= 0 || layout.row_bytes <= 0 ||
        layout.hot_block <= 0 || layout.hot_stride_bytes <= 0) {
        return "gather_row: invalid layout dimensions";
    }
    if (layout.hot_stride_bytes < layout.hot_block * layout.row_bytes) {
        return "gather_row: hot_stride_bytes must cover one physical block";
    }
    return nullptr;
}

// Returns nullptr when the layout is usable for a hot buffer holding every
// destination slot, otherwise a static message.
inline const char *ValidateLayout(const Layout &layout)
{
    if (const char *error = ValidateGeometry(layout)) {
        return error;
    }
    if (layout.hot_bytes <= 0) {
        return "gather_row: invalid layout dimensions";
    }
    if (layout.hot_bytes < RequiredHotBytes(layout)) {
        return "gather_row: hot buffer is smaller than the destination layout";
    }
    return nullptr;
}

}  // namespace gather_row
}  // namespace vllm_ascend

#endif  // GATHER_ROW_IMPL_H
