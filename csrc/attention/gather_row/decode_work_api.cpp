// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
//
// Standalone CPU wrapper for the decode HostTask work builders.
//
// The HostTask callback calls gather_row_decode_work.h directly. This small
// library exposes the same functions to CPU-only unit tests without linking
// libascendcl or torch. It is not installed with the wheel.

#include "gather_row_decode_work.h"

#include <cstdint>
#include <string>
#include <vector>

namespace {
thread_local std::string g_last_error;
}  // namespace

extern "C" {

const char *gather_row_last_error(void) { return g_last_error.c_str(); }

int gather_row_decode_work(const int32_t *source, const int32_t *destination, const int32_t *counts,
                           int64_t rows, int64_t top_k, int64_t host_rows, int64_t hot_rows,
                           int64_t hot_block, int64_t hot_stride_bytes, int64_t row_bytes,
                           int64_t max_piece_slots, int64_t *out_pairs, int64_t pair_capacity,
                           int64_t *out_pair_count, int64_t *out_segments, int64_t segment_capacity,
                           int64_t *out_segment_count)
{
    using vllm_ascend::gather_row::decode::BuildCompactPairs;
    using vllm_ascend::gather_row::decode::DecodeSegment;
    using vllm_ascend::gather_row::decode::ForEachSegment;
    using vllm_ascend::gather_row::decode::SortPairsByDstStable;
    g_last_error.clear();
    if (out_pair_count == nullptr || out_segment_count == nullptr || out_pairs == nullptr ||
        out_segments == nullptr) {
        g_last_error = "gather_row: decode work needs its output arrays";
        return -1;
    }
    *out_pair_count = 0;
    *out_segment_count = 0;
    if (pair_capacity <= 0 || segment_capacity <= 0 || max_piece_slots <= 0 || hot_block <= 0 ||
        hot_stride_bytes <= 0 || row_bytes <= 0) {
        g_last_error = "gather_row: invalid decode work capacity or geometry";
        return -1;
    }
    const int rc = BuildCompactPairs(source, destination, counts, rows, top_k, host_rows, hot_rows,
                                     out_pairs, pair_capacity, out_pair_count);
    if (rc != 0) {
        g_last_error = rc == -2 ? "gather_row: decode pairs exceed the pair capacity"
                                : "gather_row: invalid decode plan arguments";
        return rc;
    }
    std::vector<int64_t> scratch(static_cast<size_t>(*out_pair_count > 0 ? *out_pair_count : 1));
    if (SortPairsByDstStable(out_pairs, *out_pair_count, scratch.data()) != 0) {
        g_last_error = "gather_row: decode pair sort failed";
        return -1;
    }
    int64_t count = 0;
    const int walk_rc = ForEachSegment(
        out_pairs, *out_pair_count, hot_block, hot_stride_bytes, row_bytes, max_piece_slots,
        [&](const DecodeSegment &segment, const vllm_ascend::gather_row::Layout &, int) -> int {
            if (count >= segment_capacity) {
                return -3;
            }
            out_segments[4 * count + 0] = segment.slot_begin;
            out_segments[4 * count + 1] = segment.slots;
            out_segments[4 * count + 2] = segment.pair_begin;
            out_segments[4 * count + 3] = segment.pair_end;
            ++count;
            return 0;
        });
    if (walk_rc != 0) {
        g_last_error = walk_rc == -3 ? "gather_row: decode segments exceed the segment capacity"
                                     : "gather_row: decode segment walk failed";
        return walk_rc;
    }
    *out_segment_count = count;
    return 0;
}

int gather_row_decode_pack(uint8_t *staging, int64_t staging_bytes, const uint8_t *host,
                           const int64_t *pairs, int64_t pair_begin, int64_t pair_end,
                           int64_t slot_begin, int64_t slot_count, int64_t host_rows, int64_t row_bytes)
{
    g_last_error.clear();
    const int rc = vllm_ascend::gather_row::decode::PackSegmentPairs(
        staging, staging_bytes, pairs, pair_begin, pair_end, slot_begin, slot_count, host, host_rows,
        row_bytes);
    if (rc != 0) {
        g_last_error = "gather_row: decode segment pack rejected its arguments";
    }
    return rc;
}

int gather_row_decode_pack_coalesced(uint8_t *staging, int64_t staging_bytes, const uint8_t *host,
                                     const int64_t *pairs, int64_t pair_begin, int64_t pair_end,
                                     int64_t slot_begin, int64_t slot_count, int64_t host_rows,
                                     int64_t row_bytes)
{
    g_last_error.clear();
    const int rc = vllm_ascend::gather_row::decode::PackSegmentPairsCoalesced(
        staging, staging_bytes, pairs, pair_begin, pair_end, slot_begin, slot_count, host, host_rows,
        row_bytes);
    if (rc != 0) {
        g_last_error = "gather_row: decode segment pack rejected its arguments";
    }
    return rc;
}

}  // extern "C"
