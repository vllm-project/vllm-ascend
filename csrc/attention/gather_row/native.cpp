// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
//
// Standalone host-CPU gather_row.
//
// A plain shared library with no torch_npu, torch or CANN dependency, following
// the Engram host CPU row pack (csrc/engram_hixl/native.cpp: engram_pack_rows).
// Python loads it through ctypes and passes raw pointers, so a CPU-only process
// can gather without initialising CANN.
//
// The row walk itself lives in gather_row_impl.h; this file is only the host
// wrapper: layout validation, the C ABI and the thread pool.
//
// Entry points:
//
//   gather_row_pack        host cache -> host hot cache (Engram / host-side KV).
//                          The rows land directly in the hot cache.
//
//   gather_row_stage_work  the maximal runs of destination slots the plan writes,
//                          plus the (slot, src) work list, so a
//   gather_row_pack_work   slot range can be packed without re-walking the plan -
//                          this is what makes the pack/DMA billing overlap pay.
//
//   gather_row_stage       host cache -> host staging buffer, written in hot byte
//                          order for that run. The caller then moves the buffer
//                          to the device with one contiguous DMA (a pinned buffer
//                          plus one torch copy_). This is what makes a
//                          CPU-driven host->device gather viable: one DMA
//                          descriptor per 512 B row costs ~5 us, i.e. ~0.1 GB/s.
//
// Large batches are split across worker threads. `threads` (0 = auto) overrides
// the worker count; the auto ladder is tuned on A2, see README.md. Rows are
// independent except for duplicate destinations, whose final content is
// unordered in Triton as well.
//
// Buffer contract: `host` and `hot` must not overlap. Every entry point copies
// row by row with memcpy, which is only defined for disjoint source and
// destination, and an in-place compaction (host == hot) has no defined result in
// the Triton kernel either. Python checks this before crossing the ABI.

#include "gather_row_impl.h"

#include <cstdint>
#include <string>

namespace {
thread_local std::string g_last_error;

using vllm_ascend::gather_row::BlockShift;
using vllm_ascend::gather_row::Layout;
using vllm_ascend::gather_row::MakeRowWalk;
using vllm_ascend::gather_row::MakeStageWalk;
using vllm_ascend::gather_row::ProcessColumnRange;
using vllm_ascend::gather_row::RowWalk;
using vllm_ascend::gather_row::StageSpanBytes;
using vllm_ascend::gather_row::ValidateLayout;

// Work-pair encoding shared by gather_row_stage_work and gather_row_pack_work:
// the high word holds the source row (UINT32_MAX means "clear this slot"), the
// low word the destination slot. Both halves are extracted through unsigned
// types so no shift or conversion touches a negative value.
inline int64_t PairSlot(int64_t pair) { return static_cast<int64_t>(static_cast<uint64_t>(pair) & 0xffffffffULL); }

inline int64_t PairSource(int64_t pair)
{
    const uint32_t word = static_cast<uint32_t>(static_cast<uint64_t>(pair) >> 32);
    return word == UINT32_MAX ? -1 : static_cast<int64_t>(word);
}

// Worker threads scale with the bytes actually copied (rows * top_k * row_bytes),
// not with the source matrix size: a compact plan may touch far less than top_k,
// and a rows*row_bytes formula would put every decode shape on the 1-thread path.
// `requested` > 0 overrides the ladder (the Python API exposes it as `threads`).
int64_t WorkerCount(int64_t work_bytes, int64_t requested)
{
    if (requested > 0) {
        return requested;
    }
    // Tuned on A2 (910B3, 256 cores, 512 B rows): 16 threads for a ~1 MB call,
    // 32 for the L3-resident decode sizes (8.4 MB: 102 vs 13 GB/s at 48), 48 for
    // DRAM-bound calls (>=128 MB: 24 vs 21 GB/s at 32). 64 threads only adds
    // oversubscription, see the perf table in README.md.
    if (work_bytes < (1LL << 18)) {
        return 1;
    }
    if (work_bytes < (1LL << 20)) {
        return 8;
    }
    if (work_bytes < (8LL << 20)) {
        return 16;
    }
    if (work_bytes < (128LL << 20)) {
        return 32;
    }
    return 48;
}

// Runs the plan with (row, column block) units on `wanted` workers.
//
// Parallel unit is (row, column block): splitting columns keeps a small row
// count (decode with 32-480 rows, prefill staging with 1-16) from capping the
// thread count at `rows`. Column blocks never cross a row, so a single row's
// writes stay on one thread and duplicate destinations keep their order.
void RunPlan(const RowWalk &walk, int64_t wanted)
{
    const int64_t rows = walk.layout.rows;
    const int64_t top_k = walk.layout.top_k;
    int64_t col_blocks = 1;
    if (rows < wanted && top_k > 1) {
        col_blocks = (wanted + rows - 1) / rows;
        col_blocks = col_blocks < top_k ? col_blocks : top_k;
    }
    const int64_t col_chunk = (top_k + col_blocks - 1) / col_blocks;
    col_blocks = (top_k + col_chunk - 1) / col_chunk;
    const int64_t units = rows * col_blocks;
    const int64_t workers = wanted < units ? wanted : units;
    auto run_unit = [&walk, col_blocks, col_chunk](int64_t unit) {
        const int64_t row = unit / col_blocks;
        const int64_t col_begin = (unit % col_blocks) * col_chunk;
        ProcessColumnRange(walk, row, col_begin, col_begin + col_chunk);
    };

#ifdef GATHER_ROW_HAVE_OPENMP
    if (workers > 1) {
        // Persistent OpenMP pool: no per-call thread creation.
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(workers))
        for (int64_t unit = 0; unit < units; ++unit) {
            run_unit(unit);
        }
        return;
    }
#else
    (void)workers;
#endif
    for (int64_t unit = 0; unit < units; ++unit) {
        run_unit(unit);
    }
}
}  // namespace

extern "C" {

// Returns an empty string when the last call succeeded.
const char *gather_row_last_error(void) { return g_last_error.c_str(); }

int gather_row_pack(uint8_t *hot, const uint8_t *host, const int32_t *source, const int32_t *destination,
                    const int32_t *counts, const uint8_t *mask, const int32_t *state, int32_t *attention,
                    int64_t rows, int64_t top_k, int64_t host_rows, int64_t hot_rows, int64_t row_bytes,
                    int64_t hot_block, int64_t hot_stride_bytes, int64_t attention_block, int64_t hot_bytes,
                    int32_t has_attention, int32_t has_state, int64_t threads)
{
    g_last_error.clear();

    if (hot == nullptr || host == nullptr || source == nullptr || destination == nullptr) {
        g_last_error = "gather_row: hot/host/source/destination must not be null";
        return -1;
    }
    if (has_attention != 0 && attention == nullptr) {
        g_last_error = "gather_row: attention requested but pointer is null";
        return -1;
    }
    if (has_state != 0 && state == nullptr) {
        g_last_error = "gather_row: state requested but pointer is null";
        return -1;
    }

    const Layout layout{rows, top_k, host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
                        attention_block, hot_bytes};
    if (const char *error = ValidateLayout(layout)) {
        g_last_error = error;
        return -1;
    }
    if (rows == 0) {
        return 0;
    }
    // An attention tensor was requested: without a positive block stride the
    // packed index would alias, which silently produces wrong slots downstream.
    if (has_attention != 0 && attention_block <= 0) {
        g_last_error = "gather_row: attention requires a positive attention_block";
        return -1;
    }

    const RowWalk walk = MakeRowWalk(source, destination, counts, mask, state, host, hot, attention, layout);
    RunPlan(walk, WorkerCount(rows * top_k * row_bytes, threads));
    return 0;
}

// Packs slots [dst_begin, dst_begin + stage_rows) of the plan into `staging`,
// in hot-cache byte order, for a single contiguous DMA.
//
// Slots outside the run are skipped rather than clamped: the caller has already
// established that the plan covers the whole run. `stage_rows == 0` is the
// attention-only pass: no cache bytes are packed (`staging` may be null) but the
// walk still writes the packed attention indices of every column the plan covers,
// which is what a plan with no contiguous run still needs.
int gather_row_stage(uint8_t *staging, int64_t staging_bytes, int64_t dst_begin, int64_t stage_rows,
                     const uint8_t *host, const int32_t *source, const int32_t *destination,
                     const int32_t *counts, const uint8_t *mask, const int32_t *state, int32_t *attention,
                     int64_t rows, int64_t top_k, int64_t host_rows, int64_t hot_rows, int64_t row_bytes,
                     int64_t hot_block, int64_t hot_stride_bytes, int64_t attention_block,
                     int32_t has_attention, int32_t has_state, int64_t threads)
{
    g_last_error.clear();

    if (host == nullptr || source == nullptr || destination == nullptr) {
        g_last_error = "gather_row: host/source/destination must not be null";
        return -1;
    }
    if (has_attention != 0 && attention == nullptr) {
        g_last_error = "gather_row: attention requested but pointer is null";
        return -1;
    }
    if (has_state != 0 && state == nullptr) {
        g_last_error = "gather_row: state requested but pointer is null";
        return -1;
    }

    const Layout layout{rows, top_k, host_rows, hot_rows, row_bytes, hot_block, hot_stride_bytes,
                        attention_block, staging_bytes};
    if (const char *error = vllm_ascend::gather_row::ValidateGeometry(layout)) {
        g_last_error = error;
        return -1;
    }
    if (rows == 0) {
        return 0;
    }
    if (has_attention != 0 && attention_block <= 0) {
        g_last_error = "gather_row: attention requires a positive attention_block";
        return -1;
    }
    if (dst_begin < 0 || stage_rows < 0 || dst_begin + stage_rows > hot_rows) {
        g_last_error = "gather_row: staging run must be inside hot_rows";
        return -1;
    }
    int64_t span = 0;
    if (stage_rows > 0) {
        if (staging == nullptr) {
            g_last_error = "gather_row: staging buffer must not be null for a non-empty run";
            return -1;
        }
        span = StageSpanBytes(layout, BlockShift(hot_block), dst_begin, stage_rows);
        if (staging_bytes < span) {
            g_last_error = "gather_row: staging buffer is smaller than the run";
            return -1;
        }
    } else if (dst_begin != 0) {
        g_last_error = "gather_row: an empty run must start at slot 0";
        return -1;
    }

    const RowWalk walk =
        MakeStageWalk(source, destination, counts, mask, state, host, staging, attention, layout,
                      dst_begin, stage_rows);
    RunPlan(walk, WorkerCount(rows * top_k * row_bytes, threads));
    return 0;
}

// The staging work list: the maximal runs of written slots, plus one (slot, src)
// entry per copied slot, sorted by slot, plus the prefix offsets that map a slot
// range to its slice of that list.
//
// Why a work list: gather_row_stage re-walks the whole plan on every call (it
// filters by destination range), so splitting one run into N pack/DMA chunks paid
// N full plan scans and was slower than a single DMA. With the list, packing a
// slot range is a linear pass over its pairs, which is what makes the pack/DMA
// overlap pay off.
//
// One pair packs both indices into an int64: the high word is the source row, the
// low word the destination slot. A source word of UINT32_MAX means "clear this
// row" - the walk's source >= host_rows case, which the in-place gather serves by
// storing zeros. PairSlot/PairSource are the only readers of that encoding.
//
// offsets[i] is the number of pairs whose slot is < i, so a run [begin, begin +
// slots) owns pairs[offsets[begin] .. offsets[begin + slots]). Every slot inside
// a run has at least one pair, so the range is never empty and never splits a
// slot's duplicates across runs.
int gather_row_stage_work(const int32_t *source, const int32_t *destination, const int32_t *counts,
                          const uint8_t *mask, const int32_t *state, int64_t rows, int64_t top_k,
                          int64_t host_rows, int64_t hot_rows, int64_t hot_block,
                          int64_t *runs, int64_t max_runs, int64_t *out_runs,
                          int64_t *pairs, int64_t max_pairs, int64_t *out_pairs,
                          int32_t *offsets, int32_t *cursor)
{
    g_last_error.clear();
    if (out_runs == nullptr || out_pairs == nullptr) {
        g_last_error = "gather_row: stage work needs its two count outputs";
        return -1;
    }
    *out_runs = 0;
    *out_pairs = 0;
    if (source == nullptr || destination == nullptr) {
        g_last_error = "gather_row: stage work needs source and destination";
        return -1;
    }
    if (runs == nullptr || max_runs <= 0) {
        g_last_error = "gather_row: stage work needs a positive run capacity";
        return -1;
    }
    if (pairs == nullptr || max_pairs <= 0) {
        g_last_error = "gather_row: stage work needs a positive pair capacity";
        return -1;
    }
    if (offsets == nullptr || cursor == nullptr) {
        g_last_error = "gather_row: stage work needs its offset buffers";
        return -1;
    }
    if (rows < 0 || top_k <= 0 || hot_rows <= 0 || hot_block <= 0) {
        g_last_error = "gather_row: invalid stage work dimensions";
        return -1;
    }
    if (rows == 0) {
        return 0;
    }

    // Pass 1: the written slot range and how many pairs each slot owns, in one
    // walk. offsets is cleared up front because the range is not known yet; the
    // clear is a bounded memset and much cheaper than a second plan walk.
    std::memset(offsets, 0, static_cast<size_t>(hot_rows + 1) * sizeof(int32_t));
    int64_t lo = hot_rows;
    int64_t hi = -1;
    for (int64_t row = 0; row < rows; ++row) {
        if (state != nullptr && state[row] < 0) {
            continue;
        }
        int64_t count = top_k;
        if (counts != nullptr) {
            const int64_t requested = static_cast<int64_t>(counts[row]);
            count = requested < 0 ? 0 : (requested > top_k ? top_k : requested);
        }
        const int64_t base = row * top_k;
        for (int64_t col = 0; col < count; ++col) {
            const int64_t index = base + col;
            if (mask != nullptr && mask[index] == 0) {
                continue;
            }
            const int64_t src = source[index];
            const int64_t dst = destination[index];
            if (src < 0 || dst < 0 || dst >= hot_rows) {
                continue;
            }
            lo = dst < lo ? dst : lo;
            hi = dst > hi ? dst : hi;
            // counts in offsets[dst + 1], so the prefix is a single running sum.
            offsets[dst + 1] += 1;
        }
    }
    if (hi < 0) {
        return 0;
    }
    int64_t total = 0;
    for (int64_t slot = lo; slot <= hi; ++slot) {
        total += offsets[slot + 1];
        offsets[slot + 1] = static_cast<int32_t>(total);
    }
    // offsets[lo] is 0 by construction: only offsets[dst + 1] for dst >= lo was
    // incremented, so the prefix already starts at this plan's first pair.
    for (int64_t slot = lo; slot <= hi; ++slot) {
        cursor[slot] = offsets[slot];
    }
    if (total > max_pairs) {
        g_last_error = "gather_row: plan has more copies than the pair capacity";
        *out_pairs = total;
        return -1;
    }
    *out_pairs = total;

    // Pass 2: scatter every pair into its slot's slice.
    for (int64_t row = 0; row < rows; ++row) {
        if (state != nullptr && state[row] < 0) {
            continue;
        }
        int64_t count = top_k;
        if (counts != nullptr) {
            const int64_t requested = static_cast<int64_t>(counts[row]);
            count = requested < 0 ? 0 : (requested > top_k ? top_k : requested);
        }
        const int64_t base = row * top_k;
        for (int64_t col = 0; col < count; ++col) {
            const int64_t index = base + col;
            if (mask != nullptr && mask[index] == 0) {
                continue;
            }
            const int64_t src = source[index];
            const int64_t dst = destination[index];
            if (src < 0 || dst < 0 || dst >= hot_rows) {
                continue;
            }
            // One int64 per pair: high word the source row (UINT32_MAX = clear
            // this row), low word the destination slot. Built and split through
            // unsigned types: shifting a negative int64 is undefined.
            const uint32_t src_word = src >= host_rows ? UINT32_MAX : static_cast<uint32_t>(src);
            const uint64_t packed = (static_cast<uint64_t>(src_word) << 32) | static_cast<uint32_t>(dst);
            pairs[cursor[dst]++] = static_cast<int64_t>(packed);
        }
    }

    // Pass 3: the maximal covered runs, and where each run starts in pairs.
    int64_t run_count = 0;
    int64_t run_begin = -1;
    for (int64_t slot = lo; slot <= hi; ++slot) {
        const bool covered = offsets[slot + 1] > offsets[slot];
        if (covered) {
            if (run_begin < 0) {
                run_begin = slot;
            }
            continue;
        }
        if (run_begin >= 0) {
            if (run_count < max_runs) {
                runs[2 * run_count] = run_begin;
                runs[2 * run_count + 1] = slot - run_begin;
            }
            ++run_count;
            run_begin = -1;
        }
    }
    if (run_begin >= 0) {
        if (run_count < max_runs) {
            runs[2 * run_count] = run_begin;
            runs[2 * run_count + 1] = hi + 1 - run_begin;
        }
        ++run_count;
    }
    *out_runs = run_count;
    if (run_count > max_runs) {
        g_last_error = "gather_row: plan needs more destination runs than the caller allows";
        return -2;
    }
    return 0;
}

// Packs pairs[first .. last) into `staging`, in hot byte order: the destination
// slot s lands at (s - dst_begin) * row_bytes, which is the cache offset for the
// dense layout the staged path requires.
//
// Pairs are slot-sorted, so a contiguous pair range is a contiguous slot range.
// The range is split at slot boundaries, never inside a slot's duplicate group, so
// "last plan entry wins" holds exactly like the in-place walk.
//
// `staging_bytes` bounds-checks the pair range: this is a public C entry point, and
// a pair list that does not describe slots inside the caller's buffer must be
// rejected, not written past.
int gather_row_pack_work(uint8_t *staging, int64_t staging_bytes, int64_t dst_begin, const uint8_t *host,
                         const int64_t *pairs, int64_t first, int64_t last, int64_t host_rows,
                         int64_t row_bytes, int64_t threads)
{
    g_last_error.clear();
    if (staging == nullptr || host == nullptr || pairs == nullptr) {
        g_last_error = "gather_row: work pack needs staging, host and pairs";
        return -1;
    }
    if (row_bytes <= 0 || host_rows <= 0 || dst_begin < 0 || first < 0 || last < first) {
        g_last_error = "gather_row: invalid work pack geometry";
        return -1;
    }
    const int64_t count = last - first;
    if (count == 0) {
        return 0;
    }
    const int64_t first_slot = PairSlot(pairs[first]);
    const int64_t last_slot = PairSlot(pairs[last - 1]);
    if (first_slot < dst_begin || last_slot < first_slot || staging_bytes < (last_slot - dst_begin + 1) * row_bytes) {
        g_last_error = "gather_row: work pack range does not fit the staging buffer";
        return -1;
    }
    const int64_t wanted = WorkerCount(count * row_bytes, threads);
    int64_t slices = wanted < count ? wanted : count;
    slices = slices < 1 ? 1 : slices;
    // Split points, snapped forward to the next slot so a duplicate group is never
    // cut in half (see the doc comment).
    int64_t bounds[64];
    if (slices > 63) {
        slices = 63;
    }
    bounds[0] = first;
    for (int64_t slice = 1; slice < slices; ++slice) {
        int64_t cut = first + (count * slice) / slices;
        const int64_t slot = PairSlot(pairs[cut]);
        while (cut < last && PairSlot(pairs[cut]) == slot) {
            ++cut;
        }
        bounds[slice] = cut;
    }
    bounds[slices] = last;

    auto pack_range = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t pair = pairs[i];
            const int64_t slot = PairSlot(pair);
            const int64_t src = PairSource(pair);
            uint8_t *dst = staging + (slot - dst_begin) * row_bytes;
            if (src < 0) {
                std::memset(dst, 0, static_cast<size_t>(row_bytes));
            } else {
                std::memcpy(dst, host + src * row_bytes, static_cast<size_t>(row_bytes));
            }
        }
    };
#ifdef GATHER_ROW_HAVE_OPENMP
    if (slices > 1) {
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(slices))
        for (int64_t slice = 0; slice < slices; ++slice) {
            pack_range(bounds[slice], bounds[slice + 1]);
        }
        return 0;
    }
#endif
    pack_range(first, last);
    return 0;
}

}  // extern "C"
