// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
//
// Decode-only row walk for the in-graph HostTask gather.
//
// The decode swap uses the compact counts plan that the resolver fills in place
// on the device every step. This header turns that plan into address-contiguous
// segments and packs each segment in HMA hot byte order so the HostTask callback
// can move one contiguous span with a single H2D DMA.
//
// Why a separate walker instead of reusing the shared row walk:
//   * the shared work list splits runs only on slot adjacency. With the padded
//     HMA block stride (hot_stride_bytes > hot_block * row_bytes) a run that
//     crosses a physical block has a gap after the last row of the block, and a
//     contiguous DMA over it would overwrite the other layers in the shared
//     slab. A segment must be both slot-contiguous and address-contiguous:
//       slot(next) == slot(prev) + 1  &&
//       SlotBytesAt(next) == SlotBytesAt(prev) + row_bytes
//   * decode plans are filled in place on the device and re-read on every
//     replay, so no plan identity/cache is involved;
//   * the number of segments is dynamic (up to rows * top_k) and has no
//     fixed run limit; capacity is rows * top_k;
//   * the walk is single-threaded, allocation-free and only touches the columns
//     below clamp(counts[row], 0, top_k).
//
// No CANN, torch or platform headers here: this file is compiled into the
// test-only CPU wrapper and into the HostTask shared library, so both exercise
// the same implementation.

#ifndef GATHER_ROW_DECODE_WORK_H
#define GATHER_ROW_DECODE_WORK_H

#include <cstdint>
#include <cstring>
#include <limits>

#include "gather_row_impl.h"

namespace vllm_ascend {
namespace gather_row {
namespace decode {

// Pair encoding shared with the generic row walk: the high 32 bits hold the
// source row, the low 32 bits the destination slot. A source word of
// UINT32_MAX means "clear this slot": Triton masks the load to zero when
// source >= host_rows but still stores the row, so the destination row must be
// zeroed. A real source row is always in [0, host_rows) and host_rows < 2^31,
// so it can never collide with the sentinel.
constexpr uint32_t kClearSourceWord = 0xFFFFFFFFu;

// Insertion sort is cheaper below this many pairs; radix sort above it keeps
// the callback bounded for the worst-case batch 4 (4 * 2048 = 8192 pairs).
constexpr int64_t kPairSortInsertionLimit = 64;
constexpr int kPairSortRadixPasses = 4;
constexpr int kPairSortRadixBits = 8;
constexpr int kPairSortRadixBuckets = 1 << kPairSortRadixBits;
constexpr int64_t kPairSortRadixMask = kPairSortRadixBuckets - 1;

inline int64_t PairSlot(int64_t pair)
{
    return static_cast<int64_t>(static_cast<uint64_t>(pair) & 0xffffffffULL);
}

inline int64_t PairSource(int64_t pair)
{
    const uint32_t word = static_cast<uint32_t>(static_cast<uint64_t>(pair) >> 32);
    return word == kClearSourceWord ? -1 : static_cast<int64_t>(word);
}

inline int64_t EncodePair(int64_t slot, int64_t source)
{
    const uint32_t source_word = source < 0 ? kClearSourceWord : static_cast<uint32_t>(source);
    return static_cast<int64_t>((static_cast<uint64_t>(source_word) << 32) |
                                static_cast<uint32_t>(slot));
}

// Layout with just the geometry the slot address math needs. SlotBytesAt,
// StageSpanBytes and RequiredHotBytes only read hot_block, hot_stride_bytes,
// row_bytes (and hot_rows for RequiredHotBytes), so the decode walk reuses the
// single implementation in gather_row_impl.h instead of duplicating the formula.
inline Layout MakeDecodeLayout(int64_t hot_block, int64_t hot_stride_bytes, int64_t row_bytes)
{
    Layout layout{};
    layout.hot_block = hot_block;
    layout.hot_stride_bytes = hot_stride_bytes;
    layout.row_bytes = row_bytes;
    return layout;
}

struct DecodeSegment {
    int64_t slot_begin;
    int64_t slots;
    int64_t pair_begin;
    int64_t pair_end;
};

// Collects the valid (source, destination) pairs of a compact counts plan.
//
// Semantics match the Triton decode branch (gather_rows_kernel with
// PARALLEL_COLUMNS > 0):
//   * only columns below clamp(counts[row], 0, top_k) are read; stale columns are
//     never touched;
//   * source < 0, destination < 0 or destination >= hot_rows are skipped and do
//     not clear the destination;
//   * source >= host_rows is encoded as a clear row;
//   * source and destination are read as int32 and stored in the pair encoding.
// Returns 0 on success (*out_pair_count may be zero), -1 on invalid arguments
// and -2 when pairs would exceed pair_capacity (never for a plan validated by
// enqueue, which derives pair_capacity from rows * top_k).
inline int BuildCompactPairs(const int32_t *source, const int32_t *destination, const int32_t *counts,
                             int64_t rows, int64_t top_k, int64_t host_rows, int64_t hot_rows,
                             int64_t *pairs, int64_t pair_capacity, int64_t *out_pair_count)
{
    if (out_pair_count == nullptr) {
        return -1;
    }
    *out_pair_count = 0;
    if (source == nullptr || destination == nullptr || counts == nullptr || pairs == nullptr) {
        return -1;
    }
    if (rows < 0 || top_k <= 0 || host_rows <= 0 || hot_rows <= 0 || pair_capacity < 0) {
        return -1;
    }
    if (host_rows > std::numeric_limits<int32_t>::max() || hot_rows > std::numeric_limits<int32_t>::max()) {
        return -1;
    }
    if (rows > 0 && rows > std::numeric_limits<int64_t>::max() / top_k) {
        return -1;
    }
    int64_t count = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t requested = static_cast<int64_t>(counts[row]);
        const int64_t limit = requested < 0 ? 0 : (requested > top_k ? top_k : requested);
        const int64_t base = row * top_k;
        for (int64_t col = 0; col < limit; ++col) {
            const int32_t src = source[base + col];
            const int32_t dst = destination[base + col];
            if (src < 0 || dst < 0 || static_cast<int64_t>(dst) >= hot_rows) {
                continue;
            }
            if (count >= pair_capacity) {
                return -2;
            }
            const uint32_t src_word =
                static_cast<int64_t>(src) >= host_rows ? kClearSourceWord : static_cast<uint32_t>(src);
            pairs[count++] = static_cast<int64_t>((static_cast<uint64_t>(src_word) << 32) |
                                                  static_cast<uint32_t>(dst));
        }
    }
    *out_pair_count = count;
    return 0;
}

// Stable sort of pairs by destination slot ascending; equal slots keep their
// plan order (the last pair in plan order is the final value for a duplicate
// destination). No implicit allocation and no std::stable_sort: a small plan uses
// insertion sort, a large one a 4-pass 8-bit LSD radix sort over `scratch`
// (same capacity as `pairs`). Four passes leave the result back in `pairs`.
inline int SortPairsByDstStable(int64_t *pairs, int64_t pair_count, int64_t *scratch)
{
    if (pairs == nullptr || pair_count < 0) {
        return -1;
    }
    if (pair_count <= 1) {
        return 0;
    }
    if (pair_count <= kPairSortInsertionLimit) {
        for (int64_t i = 1; i < pair_count; ++i) {
            const int64_t value = pairs[i];
            const int64_t key = PairSlot(value);
            int64_t j = i - 1;
            while (j >= 0 && PairSlot(pairs[j]) > key) {
                pairs[j + 1] = pairs[j];
                --j;
            }
            pairs[j + 1] = value;
        }
        return 0;
    }
    if (scratch == nullptr || pair_count > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return -1;
    }
    int64_t *src = pairs;
    int64_t *dst = scratch;
    for (int pass = 0; pass < kPairSortRadixPasses; ++pass) {
        uint32_t bucket_count[kPairSortRadixBuckets] = {};
        const int shift = pass * kPairSortRadixBits;
        for (int64_t i = 0; i < pair_count; ++i) {
            ++bucket_count[(static_cast<uint32_t>(PairSlot(src[i])) >> shift) & kPairSortRadixMask];
        }
        uint32_t offset = 0;
        for (int bucket = 0; bucket < kPairSortRadixBuckets; ++bucket) {
            const uint32_t count = bucket_count[bucket];
            bucket_count[bucket] = offset;
            offset += count;
        }
        for (int64_t i = 0; i < pair_count; ++i) {
            const uint32_t bucket =
                (static_cast<uint32_t>(PairSlot(src[i])) >> shift) & kPairSortRadixMask;
            dst[bucket_count[bucket]++] = src[i];
        }
        int64_t *swap = src;
        src = dst;
        dst = swap;
    }
    // Four passes return the data to the array it started in; guard anyway so a
    // future pass-count change cannot silently lose the result.
    if (src != pairs) {
        std::memcpy(pairs, src, static_cast<size_t>(pair_count) * sizeof(int64_t));
    }
    return 0;
}

// Streams the address-contiguous segments of the sorted pairs.
//
// A segment starts at the first unconsumed destination slot and extends over
// consecutive slots while all of the following hold:
//   * the next slot is prev + 1 (no gap in slot space),
//   * SlotBytesAt(next) == SlotBytesAt(prev) + row_bytes (no physical block gap),
//   * the segment holds fewer than max_piece_slots slots (staging piece bound).
// All pairs of the same destination slot stay in the same segment and in plan
// order, so duplicate destinations keep "last plan entry wins". The stage span
// invariant StageSpanBytes(begin, slots) == slots * row_bytes holds for every
// emitted segment by induction on the address-contiguity condition.
//
// The visitor is called as fn(const DecodeSegment &segment, const Layout &layout,
// int block_shift); a non-zero return stops the walk and is propagated. The walk
// is streaming: no segment array is materialized and the cost is O(pairs).
template <typename Visitor>
inline int ForEachSegment(const int64_t *pairs, int64_t pair_count, int64_t hot_block,
                          int64_t hot_stride_bytes, int64_t row_bytes, int64_t max_piece_slots,
                          Visitor &&visitor)
{
    if (pairs == nullptr || pair_count < 0 || hot_block <= 0 || hot_stride_bytes <= 0 || row_bytes <= 0 ||
        max_piece_slots <= 0) {
        return -1;
    }
    if (hot_block > std::numeric_limits<int64_t>::max() / row_bytes ||
        hot_stride_bytes < hot_block * row_bytes) {
        return -1;
    }
    if (pair_count == 0) {
        return 0;
    }
    const Layout layout = MakeDecodeLayout(hot_block, hot_stride_bytes, row_bytes);
    const int block_shift = BlockShift(hot_block);
    int64_t i = 0;
    while (i < pair_count) {
        const int64_t slot_begin = PairSlot(pairs[i]);
        int64_t previous = slot_begin;
        int64_t slots = 1;
        int64_t k = i;
        while (k < pair_count && PairSlot(pairs[k]) == slot_begin) {
            ++k;
        }
        while (k < pair_count) {
            const int64_t next_slot = PairSlot(pairs[k]);
            if (next_slot != previous + 1) {
                break;
            }
            if (SlotBytesAt(layout, block_shift, next_slot) !=
                SlotBytesAt(layout, block_shift, previous) + row_bytes) {
                break;
            }
            if (slots >= max_piece_slots) {
                break;
            }
            int64_t next_k = k;
            while (next_k < pair_count && PairSlot(pairs[next_k]) == next_slot) {
                ++next_k;
            }
            previous = next_slot;
            ++slots;
            k = next_k;
        }
        const DecodeSegment segment{slot_begin, slots, i, k};
        const int rc = visitor(segment, layout, block_shift);
        if (rc != 0) {
            return rc;
        }
        i = k;
    }
    return 0;
}

// Packs one segment's pairs into a staging buffer in hot byte order:
// slot s lands at (s - slot_begin) * row_bytes; the DMA then writes
// hot_base + SlotBytesAt(slot_begin) for slot_count * row_bytes.
//
// Validates the whole public contract: slot_count > 0, staging_bytes covers the
// segment, pair range ordered and inside [slot_begin, slot_begin + slot_count),
// source rows inside host_rows. A source word of UINT32_MAX zeroes the row.
// Returns 0 on success, -1 on any contract violation.
inline int PackSegmentPairs(uint8_t *staging, int64_t staging_bytes, const int64_t *pairs,
                            int64_t pair_begin, int64_t pair_end, int64_t slot_begin,
                            int64_t slot_count, const uint8_t *host, int64_t host_rows,
                            int64_t row_bytes)
{
    if (staging == nullptr || pairs == nullptr || host == nullptr) {
        return -1;
    }
    if (row_bytes <= 0 || host_rows <= 0 || slot_begin < 0 || slot_count <= 0 || pair_begin < 0 ||
        pair_end < pair_begin) {
        return -1;
    }
    if (slot_count > std::numeric_limits<int64_t>::max() / row_bytes) {
        return -1;
    }
    if (slot_count > std::numeric_limits<int64_t>::max() - slot_begin) {
        return -1;
    }
    const int64_t slot_end = slot_begin + slot_count;
    if (staging_bytes < slot_count * row_bytes) {
        return -1;
    }
    int64_t previous_slot = -1;
    for (int64_t i = pair_begin; i < pair_end; ++i) {
        const int64_t slot = PairSlot(pairs[i]);
        if (slot < slot_begin || slot >= slot_end) {
            return -1;
        }
        if (slot < previous_slot) {
            return -1;
        }
        previous_slot = slot;
        const int64_t source = PairSource(pairs[i]);
        if (source >= host_rows) {
            return -1;
        }
        uint8_t *dst = staging + (slot - slot_begin) * row_bytes;
        if (source < 0) {
            std::memset(dst, 0, static_cast<size_t>(row_bytes));
        } else {
            std::memcpy(dst, host + source * row_bytes, static_cast<size_t>(row_bytes));
        }
    }
    return 0;
}


// Prefetches the source rows of a compact plan into L1 before the sort/segment
// walk, so the pack does not serialize a DRAM/TLB miss per row. The rows are
// prefetched every 128 bytes: one 656-byte row spans 11 cache lines and the
// hardware prefetcher covers the line pairs. Sources encoded as clear rows
// (source < 0) are skipped. Safe to call with host == nullptr (no-op).
inline void PrefetchHostRows(const uint8_t *host, const int64_t *pairs, int64_t pair_count, int64_t row_bytes)
{
    if (host == nullptr || pairs == nullptr || pair_count <= 0 || row_bytes <= 0) {
        return;
    }
#if defined(__aarch64__)
    for (int64_t i = 0; i < pair_count; ++i) {
        const int64_t source = PairSource(pairs[i]);
        if (source < 0) {
            continue;
        }
        const uint8_t *row = host + source * row_bytes;
        for (int64_t offset = 0; offset < row_bytes; offset += 128) {
            // GCC's __builtin_prefetch(..., locality=1) lowers to PLDL3KEEP on
            // AArch64, which is too weak to hide a DRAM miss here; ask for L1
            // explicitly. The callback runs on an arbitrary user thread, so the
            // prefetch is a hint only and cannot fault.
            __asm__ __volatile__("prfm pldl1keep, [%0]" ::"r"(row + offset));
        }
    }
#else
    for (int64_t i = 0; i < pair_count; ++i) {
        const int64_t source = PairSource(pairs[i]);
        if (source < 0) {
            continue;
        }
        const uint8_t *row = host + source * row_bytes;
        for (int64_t offset = 0; offset < row_bytes; offset += 128) {
            __builtin_prefetch(row + offset, 0, 3);
        }
    }
#endif
}

// Packs one segment like PackSegmentPairs, but coalesces consecutive
// (slot, source) pairs whose destination slots and source rows are both
// contiguous into a single memcpy. The pair order and duplicate-destination
// semantics are identical: equal destination slots keep "last plan entry wins"
// because an earlier run is always flushed before a later run starts.
inline int PackSegmentPairsCoalesced(uint8_t *staging, int64_t staging_bytes, const int64_t *pairs,
                                     int64_t pair_begin, int64_t pair_end, int64_t slot_begin,
                                     int64_t slot_count, const uint8_t *host, int64_t host_rows,
                                     int64_t row_bytes)
{
    if (staging == nullptr || pairs == nullptr || host == nullptr) {
        return -1;
    }
    if (row_bytes <= 0 || host_rows <= 0 || slot_begin < 0 || slot_count <= 0 || pair_begin < 0 ||
        pair_end < pair_begin) {
        return -1;
    }
    if (slot_count > std::numeric_limits<int64_t>::max() / row_bytes) {
        return -1;
    }
    if (slot_count > std::numeric_limits<int64_t>::max() - slot_begin) {
        return -1;
    }
    const int64_t slot_end = slot_begin + slot_count;
    if (staging_bytes < slot_count * row_bytes) {
        return -1;
    }
    int64_t previous_slot = -1;
    int64_t run_slot = -1;
    int64_t run_source = -1;
    int64_t run_slots = 0;
    for (int64_t i = pair_begin; i < pair_end; ++i) {
        const int64_t pair = pairs[i];
        const int64_t slot = PairSlot(pair);
        if (slot < slot_begin || slot >= slot_end || slot < previous_slot) {
            return -1;
        }
        previous_slot = slot;
        const int64_t source = PairSource(pair);
        if (source >= host_rows) {
            return -1;
        }
        if (source < 0) {
            if (run_slots > 0) {
                std::memcpy(staging + (run_slot - slot_begin) * row_bytes, host + run_source * row_bytes,
                            static_cast<size_t>(run_slots * row_bytes));
                run_slots = 0;
            }
            std::memset(staging + (slot - slot_begin) * row_bytes, 0, static_cast<size_t>(row_bytes));
            continue;
        }
        if (run_slots > 0 && slot == run_slot + run_slots && source == run_source + run_slots) {
            ++run_slots;
            continue;
        }
        if (run_slots > 0) {
            std::memcpy(staging + (run_slot - slot_begin) * row_bytes, host + run_source * row_bytes,
                        static_cast<size_t>(run_slots * row_bytes));
        }
        run_slot = slot;
        run_source = source;
        run_slots = 1;
    }
    if (run_slots > 0) {
        std::memcpy(staging + (run_slot - slot_begin) * row_bytes, host + run_source * row_bytes,
                    static_cast<size_t>(run_slots * row_bytes));
    }
    return 0;
}

}  // namespace decode
}  // namespace gather_row
}  // namespace vllm_ascend

#endif  // GATHER_ROW_DECODE_WORK_H
