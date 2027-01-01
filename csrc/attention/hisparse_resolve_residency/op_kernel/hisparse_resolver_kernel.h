// SPDX-License-Identifier: Apache-2.0
// Request-union algorithm adapted from vLLM PR #59235 (Apache-2.0).
// SIMT implementation: one AIV per contiguous request group; one launch.
// Descriptor and scratch are invocation-owned. All mutable inputs are re-read.
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "utils/debug/asc_assert.h"
#include <cstdint>
#include <type_traits>
#include "resolver_scratch.h"

namespace {
constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kTotal = kWarps;
constexpr int kError = kWarps + 2;
static_assert(kError < 64, "Prefix/error scratch exceeds reservation");
constexpr int kHit = int(0x80000000U);
constexpr int kMiss = 0x40000000;
constexpr int kSlotMask = 0xFFFF;
using vllm_ascend::hisparse::kOverlapBitmapRowsPerBit;
using vllm_ascend::hisparse::kOverlapBitmapSuffix;

__simt_callee__ inline int minimum(int a, int b) { return a < b ? a : b; }
__simt_callee__ inline int maximum(int a, int b) { return a > b ? a : b; }

// Per-warp sums suffice for a deterministic, stable block prefix scan.
// All threads participate, including masked lanes. No cross-AIV barriers.
__simt_callee__ inline int prefix(int value, __ubuf__ int* sums, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int offset = 1; offset < 32; offset *= 2) {
        int other = asc_shfl_up(value, offset, 32);
        if (lane >= offset) value += other;
    }
    if (lane == 31) sums[warp] = value;
    asc_syncthreads();
    // One warp computes all warp prefixes instead of every thread repeatedly
    // loading preceding sums. Both original block barriers remain in place.
    if (warp == 0) {
        int total = lane < kWarps ? sums[lane] : 0;
        for (int offset = 1; offset < 32; offset *= 2) {
            int other = asc_shfl_up(total, offset, 32);
            if (lane >= offset) total += other;
        }
        if (lane < kWarps) sums[lane] = total;
        if (lane == kWarps - 1) sums[kTotal] = total;
    }
    asc_syncthreads();
    return value + (warp == 0 ? 0 : sums[warp - 1]);
}

// Tile scan when a single warp covers every tile: the exclusive prefix is
// derived in registers from the warp scan, so one barrier publishes both the
// per-tile offsets and the block total. Replaces prefix()'s two barriers and
// the caller's per-batch loop barrier with a single barrier.
__simt_callee__ inline int scan_tiles_small(
    int count, __ubuf__ int* offsets, __ubuf__ int* sums, int tid, int tiles) {
    int inclusive = count;
    for (int offset = 1; offset < 32; offset *= 2) {
        const int other = asc_shfl_up(inclusive, offset, 32);
        if ((tid & 31) >= offset) inclusive += other;
    }
    if (tid == 31) sums[kTotal] = inclusive;
    if (tid < tiles) offsets[tid] = inclusive - count;
    asc_syncthreads();
    return sums[kTotal];
}

template<bool kPow2Hash>
__simt_callee__ inline int hash_slot(int key, int size, int mask) {
    const uint32_t mixed = uint32_t(key) * 2654435761U;
    if constexpr (kPow2Hash) {
        return int(mixed & uint32_t(mask));
    } else {
        return (size & (size - 1)) == 0 ? int(mixed & uint32_t(mask)) :
            int((uint64_t(mixed) * uint32_t(size)) >> 32);
    }
}

__simt_callee__ inline void store_miss(__ubuf__ uint64_t* d, int64_t index, int value) {
    if (!d[15]) return;
    if (d[56]) ((__gm__ uint8_t*)d[15])[index] = uint8_t(value);
    else ((__gm__ int32_t*)d[15])[index] = value;
}

template<bool kPow2Hash>
__simt_callee__ inline int lookup(__ubuf__ int* keys, int key, int size, int mask) {
    int h = hash_slot<kPow2Hash>(key, size, mask);
    for (int probes = 0; probes < size; ++probes) {
        int old = keys[h];
        if (old == key) return h;
        if (old == -1) return -1;
        if constexpr (kPow2Hash) {
            h = (h + 1) & mask;
        } else {
            h = h + 1 == size ? 0 : h + 1;
        }
    }
    return -1;
}

template<bool kBlock128>
__simt_callee__ inline int64_t page_to_row64(int page, int blk, int off) {
    if constexpr (kBlock128) {
        return (int64_t(page) << 7) + off;
    } else {
        return int64_t(page) * blk + off;
    }
}

template<bool kBlock128>
__simt_callee__ inline int hot_physical_row(int blk, int blk_size, int off) {
    if (blk < 0) return -1;
    const int64_t row = page_to_row64<kBlock128>(blk, blk_size, off);
    return row <= INT32_MAX ? int(row) : -1;
}

template<bool kBlock128>
__simt_callee__ inline int attention_row(int id, int blk, int64_t attn_blk_stride, int64_t attn_limit) {
    // Widen before multiplying: a later int64 addition cannot fix overflow.
    int64_t mapped = -1;
    if (id >= 0) {
        if constexpr (kBlock128) {
            mapped = int64_t(id >> 7) * attn_blk_stride + (id & 127);
        } else {
            mapped = int64_t(id / blk) * attn_blk_stride + (id % blk);
        }
    }
    return mapped >= 0 && mapped < attn_limit ? int(mapped) : -1;
}

__simt_callee__ inline void clear_failed_request(
    __gm__ int32_t* output, __gm__ int32_t* attention, __gm__ int32_t* counts,
    __gm__ int32_t* swap_counts, __gm__ int32_t* errors,
    int first, int end, int topk, int64_t attn_stride, int64_t counts_stride,
    int error_code, int tid) {
    if (tid == 0 && errors) errors[first * 8] = error_code;
    for (int row = first; row < end; ++row) {
        if (tid == 0 && swap_counts) swap_counts[row] = 0;
        if (tid == 0 && counts) counts[int64_t(row) * counts_stride] = 0;
        __gm__ int32_t* out_row = output + int64_t(row) * topk;
        __gm__ int32_t* attn_out = attention ? (attention + int64_t(row) * attn_stride) : nullptr;
        for (int i = tid; i < topk; i += kThreads) {
            out_row[i] = -1;
            if (attn_out) attn_out[i] = -1;
        }
    }
}

__simt_callee__ inline void clear_overlap_bitmap(
    __gm__ int32_t* plan, int row, int topk) {
    const int tid = threadIdx.x;
    if (tid < kOverlapBitmapSuffix) plan[int64_t(row) * (topk + kOverlapBitmapSuffix) + topk + tid] = 0;
}

__simt_callee__ inline void publish_overlap_bitmap(__gm__ int32_t* plan, int topk) {
    const int tid = threadIdx.x;
    // One lane examines one 32-position group. Both warps then publish
    // their own word without atomics or scratch. Signed duplicates also
    // read Host, so only the -1 device sentinel leaves a group unmarked.
    if (tid < 64) {
        const int start = tid * kOverlapBitmapRowsPerBit;
        const int end = minimum(start + kOverlapBitmapRowsPerBit, topk);
        bool reads_host = false;
        for (int i = start; i < end && !reads_host; ++i) reads_host = plan[i] != -1;
        const uint32_t word = asc_ballot(int(reads_host));
        if ((tid & 31) == 0) plan[topk + (tid >> 5)] = static_cast<int32_t>(word);
    }
    if (tid < kOverlapBitmapSuffix - 2) plan[topk + 2 + tid] = 0;
}

// Compact the optional attention output. Fused refill must move its signed
// Host references in lockstep with the physical attention rows.
template<bool kBlock128, int kTopk, bool kOverlap = false>
__simt_callee__ inline void compact_attention(
    __ubuf__ uint64_t* d, __ubuf__ int* scratch, int row, bool already_mapped = false) {
    const int tid = threadIdx.x;
    const int topk = kTopk ? kTopk : int(d[33]);
    const int tiles = kTopk ? ((kTopk + 31) / 32) : ((topk + 31) / 32);
    const int blk = kBlock128 ? 128 : int(d[48]);
    const int64_t attn_blk_stride = int64_t(d[51]);
    const int64_t attn_cap = int64_t(d[55]);
    auto physical = (__gm__ int32_t*)d[8];
    auto attention = (__gm__ int32_t*)d[9];
    auto plan = (__gm__ int32_t*)d[10];
    auto counts = (__gm__ int32_t*)d[11];
    const int64_t source_row = int64_t(row) * topk;
    const int64_t target_row = int64_t(row) * int64_t(d[50]);
    const int64_t plan_row = int64_t(row) * (topk + kOverlapBitmapSuffix);
    __ubuf__ int* values = scratch;
    __ubuf__ int* refills = values + topk;
    auto masks = (__ubuf__ uint32_t*)(refills + (kOverlap ? topk : 0));
    __ubuf__ int* offsets = (__ubuf__ int*)(masks + tiles);
    __ubuf__ int* sums = offsets + tiles;
    // The old hash/LRU allocation covers topk + two warp tables + prefix sums.
    // Stage before scattering: neither aliasing nor thread order may lose a row.
    for (int base = 0; base < topk; base += kThreads) {
        const int col = base + tid;
        const int value = col < topk ? (already_mapped ? attention[target_row + col] :
            attention_row<kBlock128>(physical[source_row + col], blk, attn_blk_stride, attn_cap)) : -1;
        if (col < topk) values[col] = value;
        if constexpr (kOverlap) {
            if (col < topk) refills[col] = plan[plan_row + col];
        }
        const uint32_t mask = asc_ballot(int(value >= 0));
        if ((tid & 31) == 0 && col < topk) masks[col >> 5] = mask;
    }
    asc_syncthreads();
    int total;
    if (tiles <= 32) {
        total = scan_tiles_small(tid < tiles ? __popc(masks[tid]) : 0, offsets, sums, tid, tiles);
    } else if (tiles <= kThreads) {
        const int count = tid < tiles ? __popc(masks[tid]) : 0;
        const int preceding = prefix(count, sums, tid);
        total = sums[kTotal];
        if (tid < tiles) offsets[tid] = preceding - count;
        asc_syncthreads();
    } else {
        total = 0;
        for (int base = 0; base < tiles; base += kThreads) {
            const int tile = base + tid;
            const int count = tile < tiles ? __popc(masks[tile]) : 0;
            const int preceding = prefix(count, sums, tid);
            const int tile_total = sums[kTotal];
            if (tile < tiles) offsets[tile] = total + preceding - count;
            asc_syncthreads();
            total += tile_total;
        }
    }
    for (int col = tid; col < topk; col += kThreads) {
        const int value = values[col];
        if (value >= 0) {
            const uint32_t bit = uint32_t(1) << (col & 31);
            const int destination = offsets[col >> 5] + __popc(masks[col >> 5] & (bit - 1));
            attention[target_row + destination] = value;
            if constexpr (kOverlap) plan[plan_row + destination] = refills[col];
        }
    }
    for (int col = total + tid; col < topk; col += kThreads) {
        attention[target_row + col] = -1;
        if constexpr (kOverlap) plan[plan_row + col] = -1;
    }
    if (tid == 0 && counts) counts[int64_t(row) * d[52]] = total;
    asc_syncthreads();
}

// Produce the CATLASS input in the same AIV that owns this request.
// Preserve the original attention slots and bitmap for Loop2 and native fallback.
__simt_callee__ inline void pack_gather_refill(
    __ubuf__ uint64_t* d, __ubuf__ int* scratch, int row, bool has_misses) {
    if (!d[57]) return;
    const int tid = threadIdx.x;
    const int rows = int(d[32]);
    const int topk = int(d[33]);
    const int64_t stride = topk + kOverlapBitmapSuffix;
    auto plan = (__gm__ int32_t*)d[10];
    auto attention = (__gm__ int32_t*)d[9] + int64_t(row) * d[50];
    auto source = plan + rows * stride;
    auto target = source + int64_t(rows) * topk;
    auto counts = target + int64_t(rows) * topk;
    const int64_t base = int64_t(row) * topk;
    auto masks = (__ubuf__ uint32_t*)scratch;
    const int tiles = topk / 32;  // Gather is specialized for TopK 2048.
    auto offsets = scratch + tiles;
    auto sums = offsets + tiles;
    int total = 0;
    asc_syncthreads();
    if (has_misses) {
        for (int col = tid; col < topk; col += kThreads) {
            const bool read = plan[row * stride + col] != -1 && attention[col] >= 0;
            const uint32_t mask = asc_ballot(int(read));
            if ((tid & 31) == 0) masks[col >> 5] = mask;
        }
        asc_syncthreads();
        const int count = tid < tiles ? __popc(masks[tid]) : 0;
        const int preceding = prefix(count, sums, tid);
        if (tid < tiles) offsets[tid] = preceding - count;
        total = sums[kTotal];
        asc_syncthreads();
    }
    for (int col = tid; col < topk; col += kThreads) {
        const int slot = attention[col];
        const int ref = total && slot >= 0 ? plan[row * stride + col] : -1;
        int pos = col;
        if (total) {
            const uint32_t lower = (uint32_t(1) << (col & 31)) - 1;
            const int before = offsets[col >> 5] + __popc(masks[col >> 5] & lower);
            pos = ref != -1 ? before : total + col - before;
        }
        // A duplicate reads Host for attention but only the owner writes Hot.
        source[base + pos] = ref == -1 ? (slot >= 0 ? 0 : -1) : (ref >= 0 ? ref : -2 - ref);
        target[base + pos] = ref < -1 ? -1 : slot;
    }
    if (tid == 0) counts[row] = total;
    asc_syncthreads();
}

template<bool kBlock128, int kTopk, int kHot, bool kPow2Hash, bool kOverlap>
__simt_vf__ __launch_bounds__(kThreads) inline void resolve_vf(
    __ubuf__ uint64_t* d, __ubuf__ int* scratch, int first) {
    const int tid = threadIdx.x;
    auto logical = (__gm__ int32_t*)d[0];
    auto requests = (__gm__ int32_t*)d[1];
    auto states = (__gm__ int32_t*)d[2];
    auto source = (__gm__ int32_t*)d[3];
    auto resident = (__gm__ int32_t*)d[4];
    auto table = (__gm__ int32_t*)d[5];
    auto dgi = (__gm__ int32_t*)d[6];
    auto lru = (__gm__ int16_t*)d[7];
    auto output = (__gm__ int32_t*)d[8];
    auto attention = (__gm__ int32_t*)d[9];
    auto resolved = (__gm__ int32_t*)d[10];
    auto counts = (__gm__ int32_t*)d[11];
    auto swap_host = (__gm__ int32_t*)d[12];
    auto swap_device = (__gm__ int32_t*)d[13];
    auto swap_counts = (__gm__ int32_t*)d[14];
    auto stats = (__gm__ int64_t*)d[16];
    auto errors = (__gm__ int32_t*)d[17];
    auto num_valid_rows = (__gm__ int32_t*)d[18];
    const int rows = int(d[32]);
    const int topk = kTopk ? kTopk : int(d[33]);
    const int hot = kHot ? kHot : int(d[34]);
    const int hash_size = int(d[54]);
    const int hash_mask = hash_size - 1;
    const int64_t attn_cap = int64_t(d[55]);
    const bool compact = attn_cap != 0;
    const int64_t attn_limit = compact ? attn_cap : (int64_t(INT32_MAX) + 1);
    const int64_t attn_stride = int64_t(d[50]);
    const int64_t attn_blk_stride = int64_t(d[51]);
    const int64_t counts_stride = int64_t(d[52]);
    const int64_t host_rows = int64_t(d[35]);
    const int64_t logical_stride = int64_t(d[36]);
    const int resolved_stride = kOverlap ? topk + kOverlapBitmapSuffix : topk;
    const int valid_rows = num_valid_rows ? minimum(rows, maximum(0, num_valid_rows[0])) : rows;

    if (first >= valid_rows) {
        if (tid < 8 && errors) errors[first * 8 + tid] = 0;
        for (int i = tid; i < topk; i += kThreads) {
            const int64_t index = int64_t(first) * topk + i;
            output[index] = -1;
            if (attention) attention[int64_t(first) * attn_stride + i] = -1;
            if (resolved) resolved[int64_t(first) * resolved_stride + i] = -1;
            store_miss(d, index, 0);
        }
        if (tid == 0) {
            if (counts) counts[int64_t(first) * counts_stride] = 0;
            if (swap_counts) swap_counts[first] = 0;
        }
        if constexpr (kOverlap) {
            clear_overlap_bitmap(resolved, first, topk);
            pack_gather_refill(d, scratch, first, false);
        }
        return;
    }

    const int request = requests ? requests[first] : first;
    const int state = states ? ((request >= 0 && request < int(d[37])) ? states[request] : -1) : request;
    const bool state_valid = state >= 0 && state < int(d[38]);
    const int src_cols = int(d[40]);
    const int res_cols = int(d[44]);
    const int64_t res_null = int64_t(d[47]);
    const __gm__ int32_t* src_row = (source && state_valid && request >= 0 && request < int(d[39]))
        ? (source + int64_t(request) * int64_t(d[41])) : nullptr;
    const __gm__ int32_t* res_row = (resident && state_valid && state < int(d[43]))
        ? (resident + int64_t(state) * int64_t(d[45])) : nullptr;

    // Source/Resident tables are immutable for this invocation. A complete
    // device-table proof lets every AIV translate its own row independently;
    // a mixed request still uses the original leader-owned union/LRU path.
    // The row loop handles dynamic topk, but page translation below assumes 128 tokens.
    // main generalizes resident translation to any compact 128-token layout (#23997).
    // Flash's KPool tail expands top-k to 2176 (a multiple of 8, not of 512); it also
    // translates resident rows in non-compact mode on the same 128-token pages, so keep
    // that case alongside the compact generalization rather than dropping it.
    const bool compact_pages_128 = compact && d[42] == 128 && d[46] == 128 && d[48] == 128;
    const bool flash_2176_pages_128 = topk == 2176 && d[42] == 128 && d[46] == 128 && d[48] == 128;
    if (((kBlock128 && kTopk == 2048) || compact_pages_128 || flash_2176_pages_128) && src_row && res_row && requests && attention &&
        num_valid_rows && attn_stride == topk && src_cols > 0 && res_cols > 0) {
        const int host0 = src_row[0];
        const int page0 = res_row[0];
        // The ordinary cold case returns to the old path without a page scan.
        if (host0 <= 0 || (page0 >= 0 && int64_t(page0) != res_null)) {
            bool missing = false;
            for (int col = tid; col < src_cols; col += kThreads) {
                const int host_page = src_row[col];
                const bool has_res = col < res_cols;
                const int page = has_res ? res_row[col] : -1;
                missing |= host_page > 0 && (!has_res || page < 0 || page > 0xFFFFFF || int64_t(page) == res_null);
            }
            const int lane = tid & 31;
            const uint32_t warp_missing = asc_ballot(int(missing));
            if (lane == 0) scratch[tid >> 5] = warp_missing != 0;
            asc_syncthreads();
            // Each warp reads the same flags, so the branch is uniform
            // without publishing a second reduction through shared memory.
            const bool all_resident = asc_ballot(int(lane < kWarps && scratch[lane] != 0)) == 0;
            if (compact && tid == 0) scratch[kError] = 0;
            // Every lane must finish reading the proof before fallback code
            // can repurpose this AIV's scratch for hash keys.
            asc_syncthreads();
            if (all_resident) {
                int valid_count = 0;
                bool attention_invalid = false;
                const __gm__ int32_t* log_row = logical + int64_t(first) * logical_stride;
                __gm__ int32_t* attn_out = attention + int64_t(first) * topk;
                for (int i = tid; i < topk; i += kThreads) {
                    const int token = log_row[i];
                    int host = -1;
                    int64_t device = -1;
                    if (token >= 0) {
                        const int col = token >> 7;
                        const int off = token & 127;
                        const int host_page = col < src_cols ? src_row[col] : 0;
                        if (!kOverlap && host_page > 0) {
                            const int64_t host64 = page_to_row64<true>(host_page, 128, off);
                            if (host64 >= 0 && host64 < host_rows) host = int(host64);
                        }
                        if (col < res_cols) {
                            const int page = res_row[col];
                            if (page >= 0 && int64_t(page) != res_null) device = page_to_row64<true>(page, 128, off);
                        }
                    }
                    if constexpr (kOverlap) {
                        if (device > INT32_MAX) __trap();
                    }
                    const int device32 = (device >= 0 && device <= INT32_MAX) ? int(device) : -1;
                    const int64_t index = int64_t(first) * topk + i;
                    output[index] = device32;
                    const int mapped = attention_row<true>(device32, 128, attn_blk_stride, attn_limit);
                    if constexpr (kOverlap) {
                        if (device32 >= 0 && mapped < 0) __trap();
                    }
                    attn_out[i] = mapped;
                    attention_invalid |= mapped < 0;
                    if (resolved) resolved[int64_t(first) * resolved_stride + i] = kOverlap ? -1 : host;
                    store_miss(d, index, 0);
                    valid_count += device32 >= 0 || host >= 0;
                }
                if (compact) {
                    if (attention_invalid) asc_atomic_or(scratch + kError, 1);
                    asc_syncthreads();
                    if (scratch[kError]) {
                        asc_syncthreads();
                        compact_attention<true, kTopk>(d, scratch, first, true);
                    } else if (tid == 0 && counts) {
                        counts[int64_t(first) * counts_stride] = topk;
                    }
                } else if (counts) {
                    prefix(valid_count, scratch, tid);
                    if (tid == 0) counts[int64_t(first) * counts_stride] = scratch[kTotal];
                }
                if (tid == 0 && swap_counts) swap_counts[first] = 0;
                if constexpr (kOverlap) {
                    clear_overlap_bitmap(resolved, first, topk);
                    pack_gather_refill(d, scratch, first, false);
                }
                // Nonleader error rows were untouched by the original path.
                if (errors && (first == 0 || requests[first - 1] != request) && tid < 8) errors[first * 8 + tid] = 0;
                return;
            }
        }
    }

    if (requests && first > 0 && requests[first - 1] == request) return;
    int end = first + 1;
    while (requests && end < valid_rows && requests[end] == request) ++end;
    const int num_rows = end - first;

    __ubuf__ int* keys = scratch;
    __ubuf__ int* values = keys + hash_size;
    __ubuf__ int* temp = values + hash_size;
    __ubuf__ uint32_t* masks = (__ubuf__ uint32_t*)(temp + hot);
    __ubuf__ int* offsets = (__ubuf__ int*)(masks + (hot + 31) / 32);
    __ubuf__ int* sums = offsets + (hot + 31) / 32;
    if (tid < kWarps + 8) sums[tid] = 0;
    if (tid < 8 && errors) errors[first * 8 + tid] = 0;
    asc_syncthreads();

    const int src_blk = kBlock128 ? 128 : int(d[42]);
    const int res_blk = kBlock128 ? 128 : int(d[46]);
    const int hot_blk = kBlock128 ? 128 : int(d[48]);

    int cold_references = 0;
    for (int row = first; row < end; ++row) {
        const __gm__ int32_t* log_row = logical + int64_t(row) * logical_stride;
        __gm__ int32_t* out_row = output + int64_t(row) * topk;
        __gm__ int32_t* resv_row = resolved ? (resolved + int64_t(row) * resolved_stride) : nullptr;
        int valid_count = 0;
        for (int i = tid; i < topk; i += kThreads) {
            const int token = log_row[i];
            int64_t host = token;
            int64_t device = -1;
            if (source) {
                if constexpr (kBlock128) {
                    const int col = token >= 0 ? (token >> 7) : -1;
                    const int off = token & 127;
                    const bool valid_src = src_row && token >= 0 && col < src_cols;
                    const int page_s = valid_src ? src_row[col] : 0;
                    host = valid_src && page_s > 0 ? page_to_row64<true>(page_s, 128, off) : -1;
                    if (resident && res_row && token >= 0 && col < res_cols) {
                        const int page_r = res_row[col];
                        if (page_r >= 0 && int64_t(page_r) != res_null) device = page_to_row64<true>(page_r, 128, off);
                    }
                } else {
                    int col = token >= 0 ? token / src_blk : -1;
                    const bool valid = src_row && token >= 0 && col < src_cols;
                    const int page_s = valid ? src_row[col] : 0;
                    host = valid && page_s > 0 ? page_to_row64<false>(page_s, src_blk, token % src_blk) : -1;
                    if (resident) {
                        col = token >= 0 ? token / res_blk : -1;
                        if (res_row && token >= 0 && col < res_cols) {
                            const int page_r = res_row[col];
                            if (page_r >= 0 && int64_t(page_r) != res_null) {
                                device = page_to_row64<false>(page_r, res_blk, token % res_blk);
                            }
                        }
                    }
                }
            }
            if constexpr (kOverlap) {
                // A Resident hit, including row zero, needs no Host mapping.
                if (device >= 0) {
                    if (device > INT32_MAX ||
                        attention_row<kBlock128>(int(device), hot_blk, attn_blk_stride, attn_cap) < 0) {
                        __trap();
                    }
                } else if (state_valid && host >= host_rows) {
                    __trap();
                }
            }
            const int host32 = (state_valid && host >= 0 && host < host_rows) ? int(host) : -1;
            const int device32 = (state_valid && device >= 0 && device <= INT32_MAX) ? int(device) : -1;
            out_row[i] = device32;
            if (resv_row) resv_row[i] = host32;
            store_miss(d, int64_t(row) * topk + i, 0);
            valid_count += device32 >= 0 || host32 >= 0;
            if (device32 < 0 && host32 >= 0) ++cold_references;
        }
        if (counts && !compact) {
            prefix(valid_count, sums, tid);
            if (tid == 0) counts[int64_t(row) * counts_stride] = sums[kTotal];
            asc_syncthreads();
        }
    }

    prefix(cold_references, sums, tid);
    const int total_references = sums[kTotal];
    asc_syncthreads();

    if (!state_valid || total_references == 0 || sums[kError]) {
        const bool failed = sums[kError] != 0;
        if (compact) asc_syncthreads();
        for (int row = first; row < end; ++row) {
            if (tid == 0 && swap_counts) swap_counts[row] = 0;
            if constexpr (kOverlap) {
                for (int i = tid; i < topk; i += kThreads) resolved[int64_t(row) * resolved_stride + i] = -1;
                clear_overlap_bitmap(resolved, row, topk);
            }
            if (compact) {
                compact_attention<kBlock128, kTopk>(d, scratch, row);
            } else if (attention) {
                __gm__ int32_t* attn_out = attention + int64_t(row) * attn_stride;
                const __gm__ int32_t* phys_row = output + int64_t(row) * topk;
                for (int i = tid; i < topk; i += kThreads) {
                    attn_out[i] = attention_row<kBlock128>(phys_row[i], hot_blk, attn_blk_stride, attn_limit);
                }
            }
        }
        if constexpr (kOverlap) {
            for (int row = first; row < end; ++row) pack_gather_refill(d, scratch, row, false);
        }
        if (tid == 0 && failed && errors) errors[first * 8] = -1;
        return;
    }

    // Match upstream's Resident-first path: initialize the union only when
    // the request actually needs Host/Hot resolution. Re-read translated rows.
    for (int i = tid; i < hash_size; i += kThreads) {
        keys[i] = -1;
        values[i] = 0x7FFFFFFF;
    }
    asc_syncthreads();

    for (int row = first; row < end; ++row) {
        const __gm__ int32_t* out_row = output + int64_t(row) * topk;
        const __gm__ int32_t* resv_row = resolved + int64_t(row) * resolved_stride;
        const int row_base = (row - first) * topk;
        for (int i = tid; i < topk; i += kThreads) {
            const int host = resv_row[i];
            if (out_row[i] < 0 && host >= 0) {
                int h = hash_slot<kPow2Hash>(host, hash_size, hash_mask);
                bool inserted = false;
                for (int probe = 0; probe < hash_size; ++probe) {
                    int old = keys[h];
                    if (old == -1) old = asc_atomic_cas(keys + h, -1, host);
                    if (old == -1 || old == host) {
                        const int position = row_base + i;
                        if (values[h] > position) asc_atomic_min(values + h, position);
                        inserted = true;
                        break;
                    }
                    if constexpr (kPow2Hash) {
                        h = (h + 1) & hash_mask;
                    } else {
                        h = h + 1 == hash_size ? 0 : h + 1;
                    }
                }
                if (!inserted) asc_atomic_or(sums + kError, 1);
            }
        }
    }
    asc_syncthreads();

    if (sums[kError]) {
        if constexpr (kOverlap) __trap();
        clear_failed_request(output, attention, counts, swap_counts, errors, first, end, topk,
                             attn_stride, counts_stride, -1, tid);
        return;
    }

    const __gm__ int32_t* dgi_row = dgi + int64_t(state) * hot;
    __gm__ int16_t* lru_row = lru + int64_t(state) * hot;
    const __gm__ int32_t* hot_table_row = table + int64_t(request) * int64_t(d[49]);

    // Publish all hits before choosing ANY eviction. Duplicate cached host IDs
    // protect every copy; the minimum slot is selected, matching sorted keys.
    for (int slot = tid; slot < hot; slot += kThreads) {
        const int host = dgi_row[slot];
        const int h = host >= 0 ? lookup<kPow2Hash>(keys, host, hash_size, hash_mask) : -1;
        // Save membership while every Hot slot is visited. Reuse the existing
        // partition scratch only until all LRU membership masks are complete.
        temp[slot] = int(h >= 0);
        if (h >= 0) asc_atomic_min(values + h, kHit | slot);
    }
    asc_syncthreads();

    // Compute all warp hit masks first, then scan the tile counts once.
    // Preserve the exact stable LRU order while avoiding one block scan per
    // 512-slot tile.
    bool invalid_lru = false;
    for (int base = 0; base < hot; base += kThreads) {
        const int p = base + tid;
        if constexpr (kHot > 0 && (kHot % kThreads) == 0) {
            const int slot = int(lru_row[p]);
            const bool valid_slot = slot >= 0 && slot < hot;
            invalid_lru |= !valid_slot;
            const bool member = valid_slot && temp[slot] != 0;
            const uint32_t mask = asc_ballot(int(member));
            if ((tid & 31) == 0) {
                masks[p >> 5] = mask;
                offsets[p >> 5] = __popc(mask);
            }
        } else {
            const int slot = p < hot ? int(lru_row[p]) : -1;
            const bool valid_slot = p >= hot || (slot >= 0 && slot < hot);
            invalid_lru |= !valid_slot;
            const bool member = p < hot && slot >= 0 && slot < hot && temp[slot] != 0;
            const uint32_t mask = asc_ballot(int(member));
            if ((tid & 31) == 0 && p < hot) {
                masks[p >> 5] = mask;
                offsets[p >> 5] = __popc(mask);
            }
        }
    }
    if (!kOverlap && asc_ballot(int(invalid_lru)) != 0 && (tid & 31) == 0) asc_atomic_or(sums + kError, 1);
    asc_syncthreads();
    if (!kOverlap && sums[kError]) {
        clear_failed_request(output, attention, counts, swap_counts, errors, first, end, topk,
                             attn_stride, counts_stride, -1, tid);
        return;
    }

    const int tiles = kHot ? ((kHot + 31) / 32) : ((hot + 31) / 32);
    int hit_count;
    if (tiles <= 32) {
        hit_count = scan_tiles_small(tid < tiles ? offsets[tid] : 0, offsets, sums, tid, tiles);
    } else if (tiles <= kThreads) {
        const int count = tid < tiles ? offsets[tid] : 0;
        const int preceding = prefix(count, sums, tid);
        hit_count = sums[kTotal];
        if (tid < tiles) offsets[tid] = preceding - count;
        asc_syncthreads();
    } else {
        hit_count = 0;
        for (int base = 0; base < tiles; base += kThreads) {
            const int tile = base + tid;
            const int count = tile < tiles ? offsets[tile] : 0;
            const int preceding = prefix(count, sums, tid);
            const int tile_total = sums[kTotal];
            if (tile < tiles) offsets[tile] = hit_count + preceding - count;
            asc_syncthreads();
            hit_count += tile_total;
        }
    }

    for (int p = tid; p < hot; p += kThreads) {
        const int slot = int(lru_row[p]);
        const uint32_t mask = masks[p >> 5];
        const uint32_t bit = uint32_t(1) << (p & 31);
        const bool hit = (mask & bit) != 0;
        const int rank = offsets[p >> 5] + __popc(mask & (bit - 1)) + int(hit);
        temp[hit ? rank - 1 : hot - 1 - (p - rank)] = slot;
    }
    asc_syncthreads();

    // Count distinct misses first: bounds failure must not partially mutate LRU.
    int own_misses = 0;
    for (int h = tid; h < hash_size; h += kThreads) own_misses += keys[h] >= 0 && values[h] >= 0;
    prefix(own_misses, sums, tid);
    const int total_misses = sums[kTotal];
    if constexpr (kOverlap) {
        // Validate only protected hits and selected victims, before either
        // allocation pass publishes tags, swap rows or the LRU permutation.
        const int used = hit_count + total_misses;
        if (used > int(d[53]) || total_misses > hot - hit_count) __trap();
        for (int i = tid; i < used; i += kThreads) {
            const int slot = temp[i < hit_count ? i : hot - 1 - (i - hit_count)];
            if (slot < 0 || slot >= hot) __trap();
            const int page = hot_table_row[kBlock128 ? (slot >> 7) : (slot / hot_blk)];
            // Attention stride is at least the raw block size, so this
            // check also bounds the int32 raw swap destination.
            const int off = kBlock128 ? (slot & 127) : (slot % hot_blk);
            if (page < 0 || int64_t(page) * attn_blk_stride + off >= attn_cap) __trap();
        }
    }
    asc_syncthreads();

    if (!kOverlap && (hit_count + total_misses > int(d[53]) || total_misses > hot - hit_count)) {
        clear_failed_request(output, attention, counts, swap_counts, errors, first, end, topk,
                             attn_stride, counts_stride, hit_count + total_misses, tid);
        return;
    }

    // Scan all first-reference miss flags before changing hash values.
    // Stable global-position offsets preserve duplicate ordering and victims.
    const int positions = num_rows * topk;
    const int64_t swap_base = int64_t(first) * topk;
    const int64_t base_idx = int64_t(first) * topk;
    if (positions <= minimum(tiles, kThreads) * 32) {
        for (int base = 0; base < positions; base += kThreads) {
            const int position = base + tid;
            const bool active = position < positions;
            const int64_t gidx = base_idx + position;
            const int64_t plan_index = kOverlap
                ? (int64_t(first + (kTopk == 2048 ? (position >> 11) : (position / topk))) * resolved_stride +
                   (kTopk == 2048 ? (position & 2047) : (position % topk)))
                : gidx;
            const int host = active && output[gidx] < 0 ? resolved[plan_index] : -1;
            const int h = host >= 0 ? lookup<kPow2Hash>(keys, host, hash_size, hash_mask) : -1;
            const uint32_t mask = asc_ballot(int(h >= 0 && values[h] == position));
            if ((tid & 31) == 0 && active) {
                masks[position >> 5] = mask;
                offsets[position >> 5] = __popc(mask);
            }
        }
        asc_syncthreads();
        const int pos_tiles = (positions + 31) / 32;
        if (pos_tiles <= 32) {
            scan_tiles_small(tid < pos_tiles ? offsets[tid] : 0, offsets, sums, tid, pos_tiles);
        } else {
            const int preceding = prefix(tid < pos_tiles ? offsets[tid] : 0, sums, tid);
            if (tid < pos_tiles) offsets[tid] = preceding - __popc(masks[tid]);
            asc_syncthreads();
        }
        for (int position = tid; position < positions; position += kThreads) {
            const uint32_t mask = masks[position >> 5];
            const uint32_t bit = uint32_t(1) << (position & 31);
            if (mask & bit) {
                const int rank = offsets[position >> 5] + __popc(mask & (bit - 1));
                const int64_t gidx = base_idx + position;
                const int64_t plan_index = kOverlap
                    ? (int64_t(first + (kTopk == 2048 ? (position >> 11) : (position / topk))) * resolved_stride +
                       (kTopk == 2048 ? (position & 2047) : (position % topk)))
                    : gidx;
                const int host = resolved[plan_index];
                const int h = lookup<kPow2Hash>(keys, host, hash_size, hash_mask);
                const int slot = temp[hot - 1 - rank];
                const int blk = hot_table_row[kBlock128 ? (slot >> 7) : (slot / hot_blk)];
                const int physical = hot_physical_row<kBlock128>(blk, hot_blk, kBlock128 ? (slot & 127) : (slot % hot_blk));
                values[h] = kMiss | slot;
                dgi[int64_t(state) * hot + slot] = host;
                // The temporary negative ID marks the one reference which
                // owns writeback. Duplicate references later read Host only.
                if constexpr (kOverlap) resolved[plan_index] = -2 - host;
                if (swap_host) swap_host[swap_base + rank] = host;
                if (swap_device) swap_device[swap_base + rank] = physical;
                store_miss(d, gidx, 1);
            }
        }
        asc_syncthreads();
    } else {
        int consumed = 0;
        for (int base = 0; base < positions; base += kThreads) {
            const int position = base + tid;
            const bool active = position < positions;
            const int64_t gidx = base_idx + position;
            const int64_t plan_index = kOverlap
                ? (int64_t(first + (kTopk == 2048 ? (position >> 11) : (position / topk))) * resolved_stride +
                   (kTopk == 2048 ? (position & 2047) : (position % topk)))
                : gidx;
            const int host = active && output[gidx] < 0 ? resolved[plan_index] : -1;
            const int h = host >= 0 ? lookup<kPow2Hash>(keys, host, hash_size, hash_mask) : -1;
            const bool miss = h >= 0 && values[h] == position;
            const int rank = prefix(miss, sums, tid) - 1 + consumed;
            const int tile_misses = sums[kTotal];
            if (miss) {
                const int slot = temp[hot - 1 - rank];
                const int blk = hot_table_row[kBlock128 ? (slot >> 7) : (slot / hot_blk)];
                const int physical = hot_physical_row<kBlock128>(blk, hot_blk, kBlock128 ? (slot & 127) : (slot % hot_blk));
                values[h] = kMiss | slot;
                dgi[int64_t(state) * hot + slot] = host;
                if constexpr (kOverlap) resolved[plan_index] = -2 - host;
                if (swap_host) swap_host[swap_base + rank] = host;
                if (swap_device) swap_device[swap_base + rank] = physical;
                store_miss(d, gidx, 1);
            }
            asc_syncthreads();
            consumed += tile_misses;
        }
    }

    const int remaining = hot - hit_count - total_misses;
    for (int p = tid; p < hot; p += kThreads) {
        const int source_pos = p < remaining ? hot - 1 - total_misses - p :
            (p < remaining + total_misses ? hot - 1 - (p - remaining) : p - remaining - total_misses);
        lru_row[p] = int16_t(temp[source_pos]);
    }

    // The successful union path leaves kError clear. Its final barrier below
    // also retires all LRU readers before any compaction reuses scratch.
    bool attention_invalid = false;
    for (int row = first; row < end; ++row) {
        if (tid == 0 && swap_counts) swap_counts[row] = minimum(topk, maximum(0, total_misses - (row - first) * topk));
        __gm__ int32_t* out_row = output + int64_t(row) * topk;
        __gm__ int32_t* resv_row = resolved + int64_t(row) * resolved_stride;
        __gm__ int32_t* attn_out = attention ? (attention + int64_t(row) * attn_stride) : nullptr;
        for (int i = tid; i < topk; i += kThreads) {
            int physical = out_row[i];
            const int reference = resv_row[i];
            const bool writer = kOverlap && reference < -1;
            const int host = writer ? -2 - reference : reference;
            int plan = -1;
            if (physical < 0 && host >= 0) {
                const int h = lookup<kPow2Hash>(keys, host, hash_size, hash_mask);
                const int entry = values[h];
                const int slot = entry & kSlotMask;
                const int blk = hot_table_row[kBlock128 ? (slot >> 7) : (slot / hot_blk)];
                physical = hot_physical_row<kBlock128>(blk, hot_blk, kBlock128 ? (slot & 127) : (slot % hot_blk));
                if constexpr (kOverlap) {
                    if (entry >= 0 && (entry & kMiss)) plan = writer ? host : -2 - host;
                }
            }
            if constexpr (kOverlap) resv_row[i] = plan;
            out_row[i] = physical;
            if (attn_out) {
                const int mapped = attention_row<kBlock128>(physical, hot_blk, attn_blk_stride, attn_limit);
                attn_out[i] = mapped;
                attention_invalid |= mapped < 0;
            }
        }
    }

    if (compact) {
        if (attention_invalid) asc_atomic_or(sums + kError, 1);
        asc_syncthreads();
        if (sums[kError]) {
            asc_syncthreads();
            for (int row = first; row < end; ++row) compact_attention<kBlock128, kTopk, kOverlap>(d, scratch, row, true);
        } else if (tid == 0 && counts) {
            for (int row = first; row < end; ++row) counts[int64_t(row) * counts_stride] = topk;
        }
    }
    if constexpr (kOverlap) {
        for (int row = first; row < end; ++row) {
            if (total_misses == 0) {
                clear_overlap_bitmap(resolved, row, topk);
            } else {
                // Both compaction paths reach a barrier before reading the final plan.
                publish_overlap_bitmap(resolved + int64_t(row) * resolved_stride, topk);
            }
            pack_gather_refill(d, scratch, row, total_misses > 0);
        }
    }
    if (tid == 0 && stats) {
        asc_atomic_add(stats, int64_t(total_references - total_misses));
        asc_atomic_add(stats + 1, int64_t(total_misses));
    }
}
}  // namespace
