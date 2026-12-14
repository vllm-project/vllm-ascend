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
 * \brief Single implementation of the HiSparse gather_row row walk.
 *
 * Compiled into the standalone host library (native.cpp). Keep this file free of
 * CANN, torch and platform includes: the library only provides pointers, a
 * layout and a row range.
 *
 * Semantics mirror vllm_ascend/ops/triton/hisparse.py::gather_rows_kernel:
 *   - state[row] < 0 marks a padding row: no copy, attention is still written
 *     as -1 (the Triton attention store sits outside the copy branch);
 *   - compact mode (counts present): col < clamp(counts[row], 0, top_k);
 *   - mask mode (mask present): only mask[row, col] != 0 is copied;
 *   - source < 0, destination < 0 or destination >= hot_rows: no copy;
 *   - source >= host_rows: the Triton load is masked to zero but still stored,
 *     so the destination row is cleared;
 *   - attention, when present, receives
 *       destination / hot_block * attention_block + destination % hot_block,
 *     or -1 for a padding row or a negative destination.
 *
 * The same walk also packs a run of slots into a host staging buffer in hot
 * byte order (MakeStageWalk / gather_row_stage), so the CPU can hand the device
 * one contiguous DMA per run instead of one descriptor per row.
 */

#ifndef GATHER_ROW_IMPL_H
#define GATHER_ROW_IMPL_H

#include <cstdint>
#include <cstring>

namespace vllm_ascend {
namespace gather_row {

// Attention index for padding rows and invalid destinations.
constexpr int32_t kInvalidIndex = -1;

// Host-side layout of the two caches plus the destination swizzle. Every field
// is validated once by ValidateLayout, so the row walk can skip bound checks.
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

// Bytes of cache order covered by slots [dst_begin, dst_begin + stage_rows): the
// staging buffer a gather_row_stage call writes, i.e. exactly what one DMA moves.
inline int64_t StageSpanBytes(const Layout &layout, int block_shift, int64_t dst_begin, int64_t stage_rows)
{
    return SlotBytesAt(layout, block_shift, dst_begin + stage_rows - 1) + layout.row_bytes -
           SlotBytesAt(layout, block_shift, dst_begin);
}

// Returns nullptr when the layout geometry is usable, otherwise a static
// message. Independent of the buffer size, so the staging variant (which covers
// one run, not the whole cache) can reuse it.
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

struct RowWalk {
    const int32_t *source;
    const int32_t *destination;
    const int32_t *counts;
    const uint8_t *mask;
    const int32_t *state;
    const uint8_t *host;
    uint8_t *hot;
    int32_t *attention;
    Layout layout;
    bool compact;
    bool masked;
    int block_shift;
    // Destination slots this walk may write: [dst_begin, dst_end). For the hot
    // path that is exactly [0, hot_rows) and `hot` is the cache. For a staging
    // run, `hot` is a host buffer holding the bytes of slots [dst_begin, dst_end)
    // in hot-cache order, so a single DMA can land them (see gather_row_stage).
    int64_t dst_begin;
    int64_t dst_end;
    // Cache byte offset of dst_begin: a staging run starts at its own first slot,
    // not at slot 0, so offsets inside the staging buffer are cache offsets minus
    // this base. The run is contiguous in cache bytes whether or not dst_begin is
    // block aligned, because the swizzle is linear inside and across blocks.
    int64_t hot_base;
};

inline RowWalk MakeRowWalk(const int32_t *source, const int32_t *destination, const int32_t *counts,
                           const uint8_t *mask, const int32_t *state, const uint8_t *host, uint8_t *hot,
                           int32_t *attention, const Layout &layout)
{
    RowWalk walk{source, destination, counts, mask, state, host, hot, attention, layout,
                 counts != nullptr, mask != nullptr, BlockShift(layout.hot_block), 0, layout.hot_rows, 0};
    return walk;
}


// Same walk, but writing slots [dst_begin, dst_begin + stage_rows) into `staging`.
// The staging bytes are byte-identical to hot[cache offset of dst_begin : ...], so
// one DMA of that range lands the run. Works for any dst_begin.
inline RowWalk MakeStageWalk(const int32_t *source, const int32_t *destination, const int32_t *counts,
                             const uint8_t *mask, const int32_t *state, const uint8_t *host,
                             uint8_t *staging, int32_t *attention, const Layout &layout,
                             int64_t dst_begin, int64_t stage_rows)
{
    const int shift = BlockShift(layout.hot_block);
    RowWalk walk{source, destination, counts, mask, state, host, staging, attention, layout,
                 counts != nullptr, mask != nullptr, shift, dst_begin, dst_begin + stage_rows,
                 SlotBytesAt(layout, shift, dst_begin)};
    return walk;
}

// Byte offset of destination slot `dst` inside the buffer `walk.hot` points at.
// Slots are numbered from `dst_begin`, which is 0 for the hot path.
inline int64_t RowOffset(const RowWalk &walk, int64_t dst)
{
    return SlotBytesAt(walk.layout, walk.block_shift, dst) - walk.hot_base;
}

inline int64_t PackedAttention(const RowWalk &walk, int64_t dst)
{
    int64_t block;
    int64_t in_block;
    if (walk.block_shift >= 0) {
        block = dst >> walk.block_shift;
        in_block = dst & ((int64_t{1} << walk.block_shift) - 1);
    } else {
        block = dst / walk.layout.hot_block;
        in_block = dst % walk.layout.hot_block;
    }
    return block * walk.layout.attention_block + in_block;
}

// One whole-row memcpy. The row walk serves 256-1024 B rows, which are
// latency/bandwidth bound rather than call-overhead bound; a hand-written 64 B
// block loop and a 16 B ldp/stp loop both measured the same as libc, so libc is
// what ships.
inline void CopyRow(uint8_t *dst, const uint8_t *src, int64_t bytes)
{
    __builtin_prefetch(src, 0, 3);
    __builtin_prefetch(dst, 1, 3);
    std::memcpy(dst, src, static_cast<size_t>(bytes));
}

// Copies one column entry. Kept as a separate function so the unrolled loop below
// can hoist several index loads before the first copy.
template <bool kMasked>
inline void CopyOne(const RowWalk &walk, int64_t index, int64_t src, int64_t dst)
{
    if (kMasked && walk.mask[index] == 0) {
        return;
    }
    const Layout &layout = walk.layout;
    if (src < 0 || dst < walk.dst_begin || dst >= walk.dst_end) {
        return;
    }
    const int64_t offset = RowOffset(walk, dst);
    if (src >= layout.host_rows) {
        std::memset(walk.hot + offset, 0, static_cast<size_t>(layout.row_bytes));
    } else {
        CopyRow(walk.hot + offset, walk.host + src * layout.row_bytes, layout.row_bytes);
    }
}

inline void WriteAttention(const RowWalk &walk, int64_t index, int64_t dst, bool padding)
{
    walk.attention[index] = static_cast<int32_t>(
        (!padding && dst >= 0) ? PackedAttention(walk, dst) : kInvalidIndex);
}

// Processes columns [col_begin, col_end) of one row. Splitting a row is what lets
// a small `rows` (decode with 32-480 rows, prefill staging with 1-16) still use
// every worker: the parallel unit is (row, column block), not (row).
//
// The column loop is unrolled four wide and hoists the four index pairs before
// the first copy: the plan indices are the only unpredictable loads in the loop,
// and one dependent load per element costs a full memory latency (~140 ns per
// element measured on A2).
template <bool kAttention, bool kMasked>
inline void ProcessColumnRangeImpl(const RowWalk &walk, int64_t row, int64_t col_begin, int64_t col_end)
{
    const Layout &layout = walk.layout;
    const bool padding = (walk.state != nullptr) && (walk.state[row] < 0);
    int64_t count = layout.top_k;
    if (walk.compact) {
        const int64_t requested = static_cast<int64_t>(walk.counts[row]);
        count = requested < 0 ? 0 : (requested > layout.top_k ? layout.top_k : requested);
    }
    if (col_end > count) {
        col_end = count;
    }
    const int64_t base = row * layout.top_k;
    int64_t col = col_begin;
    for (; col + 4 <= col_end; col += 4) {
        const int64_t index = base + col;
        const int32_t src0 = walk.source[index];
        const int32_t src1 = walk.source[index + 1];
        const int32_t src2 = walk.source[index + 2];
        const int32_t src3 = walk.source[index + 3];
        const int32_t dst0 = walk.destination[index];
        const int32_t dst1 = walk.destination[index + 1];
        const int32_t dst2 = walk.destination[index + 2];
        const int32_t dst3 = walk.destination[index + 3];
        if (kAttention) {
            WriteAttention(walk, index, dst0, padding);
            WriteAttention(walk, index + 1, dst1, padding);
            WriteAttention(walk, index + 2, dst2, padding);
            WriteAttention(walk, index + 3, dst3, padding);
        }
        if (padding) {
            continue;
        }
        CopyOne<kMasked>(walk, index, src0, dst0);
        CopyOne<kMasked>(walk, index + 1, src1, dst1);
        CopyOne<kMasked>(walk, index + 2, src2, dst2);
        CopyOne<kMasked>(walk, index + 3, src3, dst3);
        // Warm the next block's first source rows; the row walk is pointer
        // chasing, so the hardware prefetcher cannot see the next row.
        if (col + 4 < col_end) {
            const int32_t next_src = walk.source[index + 4];
            if (next_src >= 0 && next_src < layout.host_rows) {
                __builtin_prefetch(walk.host + next_src * layout.row_bytes, 0, 3);
            }
        }
    }
    for (; col < col_end; ++col) {
        const int64_t index = base + col;
        const int64_t dst = walk.destination[index];
        if (kAttention) {
            WriteAttention(walk, index, dst, padding);
        }
        if (padding) {
            continue;
        }
        CopyOne<kMasked>(walk, index, walk.source[index], dst);
        if (col + 1 < col_end) {
            const int64_t next_src = static_cast<int64_t>(walk.source[index + 1]);
            if (next_src >= 0 && next_src < layout.host_rows) {
                __builtin_prefetch(walk.host + next_src * layout.row_bytes, 0, 3);
            }
            const int64_t next_dst = static_cast<int64_t>(walk.destination[index + 1]);
            // walk.hot is null on the attention-only staging pass (no run to pack).
            if (walk.hot != nullptr && next_dst >= 0 && next_dst < layout.hot_rows) {
                __builtin_prefetch(walk.hot + RowOffset(walk, next_dst), 1, 3);
            }
        }
    }
}

inline void ProcessColumnRange(const RowWalk &walk, int64_t row, int64_t col_begin, int64_t col_end)
{
    if (walk.attention != nullptr) {
        if (walk.masked) {
            ProcessColumnRangeImpl<true, true>(walk, row, col_begin, col_end);
        } else {
            ProcessColumnRangeImpl<true, false>(walk, row, col_begin, col_end);
        }
    } else if (walk.masked) {
        ProcessColumnRangeImpl<false, true>(walk, row, col_begin, col_end);
    } else {
        ProcessColumnRangeImpl<false, false>(walk, row, col_begin, col_end);
    }
}

}  // namespace gather_row
}  // namespace vllm_ascend

#endif  // GATHER_ROW_IMPL_H
