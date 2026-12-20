// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vllm_ascend::hisparse {
// Extend the existing ACLNN miss-mask mode (0/1) without changing its ABI.
// A refill plan and a separate miss mask are mutually exclusive.
inline constexpr int64_t kRefillPlanMode = 2;

// One bit per 32 compact attention positions. Two words cover TopK=2048;
// eight words keep every plan row aligned for the attention kernel.
inline constexpr int32_t kOverlapBitmapSuffix = 8;
inline constexpr int32_t kOverlapBitmapRowsPerBit = 32;
inline constexpr int32_t kOverlapBitmapMaxTopK = 64 * kOverlapBitmapRowsPerBit;

constexpr bool is_overlap_bitmap_width(int64_t topk, int64_t width) {
    return topk > 0 && topk <= kOverlapBitmapMaxTopK && topk % kOverlapBitmapSuffix == 0 &&
           width == topk + kOverlapBitmapSuffix;
}

// SIMT kernels must reserve DCache space out of the UB capacity reported by
// GetCoreMemSize before declaring local memory via SetLocalMemorySize (the
// same pattern as scatter_nd_update_sk on this target).
inline constexpr uint64_t kResolverDcacheReserveBytes = 32 * 1024;
// Host-side static upper bound: A5 reports 256 KiB of UB per AIV, minus the
// DCache reservation. Used only where the platform API is unavailable.
inline constexpr uint64_t kResolverMaxSimtUbBytes = 256 * 1024 - kResolverDcacheReserveBytes;
inline constexpr uint64_t kResolverDescriptorBytes = 512;

inline constexpr uint64_t resolver_simt_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverDcacheReserveBytes ?
        platform_ub_bytes - kResolverDcacheReserveBytes : 0;
}

constexpr uint64_t resolver_scratch_words(uint64_t hot, uint64_t hash_size) {
    const uint64_t tiles = (hot + 31) / 32;
    return (2 * hash_size + hot + 2 * tiles + 64 + 15) / 16 * 16;
}

constexpr uint64_t resolver_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    return resolver_scratch_words(hot, hash_size) * sizeof(int32_t) + kResolverDescriptorBytes;
}

constexpr uint64_t resolver_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t hash_size = 1;
    while (hash_size <= union_rows) hash_size <<= 1;
    const uint64_t tiles = (hot + 31) / 32;
    const uint64_t fixed_words = hot + 2 * tiles + 64;
    const uint64_t available_words = (ub_budget - kResolverDescriptorBytes) / 64 * 16;
    const uint64_t max_hash_size = (available_words - fixed_words) / 2;
    return hash_size < max_hash_size ? hash_size : max_hash_size;
}

// arch22 kernels use scalar/vector UB storage without the SIMT DCache
// reservation; the runtime reserve is 16 KiB. Hot tags are streamed from GM
// into a 1-bit hit bitmap instead of keeping a full hot-tag row resident in UB,
// and hash values plus the LRU permutation store int16 slot IDs. Keeping 10
// tiles of vector scratch above the permutation preserves vectorized union,
// and emit while fitting MTP7+ (hot >= 16384) inside 176 KiB UB.
inline constexpr uint64_t kResolverMaxHotSlots = 32768;
inline constexpr uint64_t kResolverFp32ExactLimit = 1ULL << 24;
inline constexpr uint64_t kResolverArch22ReserveBytes = 16 * 1024;
inline constexpr uint64_t kResolverArch22Tile = 256;
inline constexpr uint64_t kResolverArch22VecChunk = 512;
inline constexpr uint64_t kResolverArch22VecMaskWords = kResolverArch22VecChunk / 32;
inline constexpr uint64_t kResolverArch22HashBuildWideChunk = 2 * kResolverArch22VecChunk;
inline constexpr uint64_t kResolverArch22FastBlockSize = 128;
inline constexpr uint64_t kResolverArch22MinCoopCores = 2;
// UB reservation policy for legacy valuesBuffer: only reserve extra space for
// resident page tables when hot >= 3072 so tiny hot configs do not inflate UB.
// PublishResident() itself gates on actual valuesBytes/orderWords, not this value.
inline constexpr uint64_t kResolverArch22MinResidentHot = 3072;
inline constexpr uint64_t kResolverArch22MaxResidentColumns = 2048;
inline constexpr uint64_t kResolverArch22OrderScratchWords = 10 * kResolverArch22Tile;
// Minimum order[] words required across cooperative & single-group vector stages:
// 1024-wide BuildColdHashTableVec uses 9 * 1024 = 9216 words (also envelopes
// TranslateTiles512Vec's 16 * 512 = 8192 and ProcessSingleGroupVec's 7808 + 1024 = 8832).
inline constexpr uint64_t kResolverArch22CoopMinOrderWords = 9 * kResolverArch22HashBuildWideChunk;
// Single-core phase 2 has 15 tiles and six masks followed by a 256-byte aligned bitmap.
inline constexpr uint64_t kResolverArch22HitBitmapOffset =
    (15 * kResolverArch22VecChunk + 6 * kResolverArch22VecMaskWords + 63) & ~63ULL;
// Vector scratch words needed by CoopMergeAndExtractMisses above ordBuf[0..union_rows):
// 5 x 512-wide tiles (h32, hOff, vGathered, vF, hFiltered) + 64-word aligned mask = 2624 words.
inline constexpr uint64_t kResolverArch22MergeScratchWords =
    5 * kResolverArch22VecChunk + 4 * kResolverArch22VecMaskWords;
// Vector scratch words needed by PartitionLru512Vec and 512-wide BuildColdHashTableVec:
// 8 x 512-wide tiles + 4 x 16-word masks/LUT = 4160 words.
inline constexpr uint64_t kResolverArch22LruVecExtraWords =
    8 * kResolverArch22VecChunk + 4 * kResolverArch22VecMaskWords;
// Minimum extra[] words required by cooperative Step 1B/2/3/4 vector kernels:
// 128-word (512B) aligned ceiling above the 512-wide vector scratch (4160 -> 4224).
inline constexpr uint64_t kResolverArch22CoopMinExtraWords =
    ((kResolverArch22LruVecExtraWords + 127ULL) & ~127ULL);
// Vector scratch reserve (words) kept for 1024-wide hash build & cooperative path
// when auto-expanding the power-of-two hash table to reduce probe collisions.
inline constexpr uint64_t kResolverArch22PreferredExtraWords = kResolverArch22CoopMinOrderWords;
// CoopEmitSwapListsVec slices values[] (int16) into 8 x 512 int32 scratch tiles (4096 int32s),
// requiring at least 8192 int16 hash slots (also envelopes CoopEmitRows' keys[] scratch: 6704 int32s).
inline constexpr uint64_t kResolverArch22SwapListValuesWords = 8 * kResolverArch22VecChunk;
inline constexpr uint64_t kResolverArch22CoopMinHashSize =
    kResolverArch22SwapListValuesWords * (sizeof(int32_t) / sizeof(int16_t));
inline constexpr uint64_t kResolverArch22MaxHashSize = 32768;
// int16 slot sentinel headroom: 32767 is reserved by signed int16 max bounds check.
inline constexpr uint64_t kResolverArch22CoopMaxHotSlots = 32766;
// Cooperative ws.metaG layout (int32 word offsets; each slot is 64B = 16 int32s):
//   [0 .. Zone1Off)                 : Zone 0 — group header (8 int32s, padded to 256B)
//   [Zone1Off .. Zone1Off + k*16)   : Zone 1 — Step 1A fallback / Step 2 per-core hit counts
//   [Zone2Off .. Zone2Off + p3W*16) : Zone 2 — Step 3 per-worker LRU counts (disjoint from Step 2 Zone 1)
inline constexpr uint64_t kResolverArch22MetaSlotWords = 16;
inline constexpr uint64_t kResolverArch22MetaZone1Off = 64;
inline constexpr uint64_t kResolverArch22MaxHotChunks =
    kResolverArch22CoopMaxHotSlots / kResolverArch22VecChunk;
inline constexpr uint64_t kResolverArch22Step2ChunksPerCore = 2;    // ping-pong double buffering
inline constexpr uint64_t kResolverArch22Step3ChunksPerWorker = 4;  // keep LRU slices UB-resident
inline constexpr uint64_t kResolverArch22MaxStep2Cores =
    (kResolverArch22MaxHotChunks + kResolverArch22Step2ChunksPerCore - 1) /
    kResolverArch22Step2ChunksPerCore;
inline constexpr uint64_t kResolverArch22Step2MergeChunk = 2048;
// Worst-case Step 2 merge tasks: each active core emits ceil(cnt_s / chunk) tasks,
// and sum(cnt_s) <= kResolverArch22CoopMaxHotSlots.
inline constexpr uint64_t kResolverArch22MaxStep2MergeTasks =
    kResolverArch22MaxStep2Cores + kResolverArch22CoopMaxHotSlots / kResolverArch22Step2MergeChunk;
inline constexpr uint64_t kResolverArch22MaxStep3Workers =
    kResolverArch22MaxHotChunks / kResolverArch22Step3ChunksPerWorker;
static_assert((kResolverArch22MaxStep2Cores + kResolverArch22MaxStep2MergeTasks) * 2 <= 2 * kResolverArch22Tile,
              "Step 2 (core, count) table plus merge task list must fit in ioBuffer");
static_assert((1 + kResolverArch22MaxStep3Workers) * kResolverArch22MetaSlotWords <= 2 * kResolverArch22Tile,
              "Step 3 worker metadata slots must fit in ioBuffer");
inline constexpr uint64_t kResolverArch22MetaZone2Off =
    kResolverArch22MetaZone1Off + kResolverArch22MaxStep2Cores * kResolverArch22MetaSlotWords;

inline constexpr uint64_t resolver_arch22_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverArch22ReserveBytes ?
        platform_ub_bytes - kResolverArch22ReserveBytes : 0;
}

#if defined(__CCE_AICORE__)
#define HISPARSE_ARCH22_LAYOUT __aicore__ inline
#else
#define HISPARSE_ARCH22_LAYOUT constexpr
#endif

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_align(uint64_t bytes) {
    return (bytes + 31) / 32 * 32;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_perm_words(uint64_t hot) {
    return (hot + 15) / 16 * 8;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_order_words(uint64_t hot) {
    return resolver_arch22_perm_words(hot) + kResolverArch22OrderScratchWords;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_order_bytes(uint64_t hot) {
    return resolver_arch22_order_words(hot) * sizeof(int32_t);
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_values_bytes(uint64_t hot, uint64_t hash_size) {
    const uint64_t resident_cols = hash_size < kResolverArch22MaxResidentColumns
        ? hash_size : kResolverArch22MaxResidentColumns;
    const uint64_t slots_bytes = hash_size * sizeof(int16_t);
    const uint64_t resident_bytes = hot >= kResolverArch22MinResidentHot
        ? resident_cols * sizeof(int32_t) : 0;
    return resolver_arch22_align(slots_bytes > resident_bytes ? slots_bytes : resident_bytes);
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    return resolver_arch22_align(hash_size * sizeof(int32_t)) +
           resolver_arch22_values_bytes(hot, hash_size) +
           resolver_arch22_order_bytes(hot) +
           2 * kResolverArch22Tile * sizeof(int32_t) +
           kResolverDescriptorBytes;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_coop_order_words(uint64_t union_rows) {
    // CoopMergeAndExtractMisses places ordBuf[0..union_rows) (int16) below kResolverArch22MergeScratchWords.
    const uint64_t union_need = (((union_rows + 1) / 2) + kResolverArch22MergeScratchWords + 7) & ~7ULL;
    return union_need > kResolverArch22CoopMinOrderWords ? union_need : kResolverArch22CoopMinOrderWords;
}

// The 512-wide hash build needs only nine tiles. Translation, the phase 2
// bitmap and the padded evict list determine the remaining order[] footprint.
HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_single_order_words(uint64_t hot, uint64_t union_rows) {
    const uint64_t bitmap_end = kResolverArch22HitBitmapOffset + (hot + 255) / 256 * 8;
    const uint64_t translation = 16 * kResolverArch22VecChunk;
    const uint64_t scratch = bitmap_end > translation ? bitmap_end : translation;
    const uint64_t evict = ((union_rows + 63) & ~63ULL) / 2;
    return scratch > evict ? scratch : evict;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_coop_min_extra_words(uint64_t hot, uint64_t union_rows) {
    // The two paths reuse work[] at different times. Only the single-core
    // path needs a full ordered copy in extra[]. The cooperative merge
    // compacts misses in order[]. Budget the larger of the two totals.
    const uint64_t saved = ((union_rows + 63) & ~63ULL) / 2;
    const uint64_t single = resolver_arch22_single_order_words(hot, union_rows) + saved;
    const uint64_t coop = resolver_arch22_coop_order_words(union_rows);
    return single > coop + kResolverArch22CoopMinExtraWords ? single - coop : kResolverArch22CoopMinExtraWords;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_coop_extra_words(
    uint64_t hot, uint64_t union_rows, uint64_t hash_size, uint64_t ub_budget) {
    const uint64_t coop_ord_w = resolver_arch22_coop_order_words(union_rows);
    const uint64_t used_bytes = resolver_arch22_align(hash_size * sizeof(int32_t)) +
                                resolver_arch22_values_bytes(hot, hash_size) +
                                coop_ord_w * sizeof(int32_t) +
                                2ULL * kResolverArch22Tile * sizeof(int32_t) +
                                kResolverDescriptorBytes;
    return used_bytes < ub_budget ? (((ub_budget - used_bytes) & ~255ULL) / sizeof(int32_t)) : 0ULL;
}

inline constexpr uint64_t kResolverArch22WsAlignBytes = 64;

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_align64(uint64_t bytes) {
    return (bytes + kResolverArch22WsAlignBytes - 1ULL) & ~(kResolverArch22WsAlignBytes - 1ULL);
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_coop_meta_bytes(uint64_t aiv_num) {
    const uint64_t zone1_end = kResolverArch22MetaZone1Off + aiv_num * kResolverArch22MetaSlotWords;
    const uint64_t zone2_end = kResolverArch22MetaZone2Off +
                               kResolverArch22MaxStep3Workers * kResolverArch22MetaSlotWords;
    const uint64_t total_words = zone1_end > zone2_end ? zone1_end : zone2_end;
    return resolver_arch22_align64(total_words * sizeof(int32_t));
}

struct ResolverArch22CoopWsLayout {
    uint64_t keys_off;
    uint64_t values_off;
    uint64_t ordered_off;
    uint64_t bitmap_off;
    uint64_t p2_hits_off;
    uint64_t p3_evict_off;
    uint64_t p3_hits_off;
    uint64_t meta_off;
    uint64_t stride_bytes;
};

HISPARSE_ARCH22_LAYOUT ResolverArch22CoopWsLayout resolver_arch22_coop_ws_layout(
    uint64_t hot, uint64_t hash_size, uint64_t aiv_num) {
    ResolverArch22CoopWsLayout layout{};
    uint64_t off = 0;
    layout.keys_off = off;
    off += resolver_arch22_align64(hash_size * sizeof(int32_t));
    layout.values_off = off;
    off += resolver_arch22_align64(hash_size * sizeof(int16_t));
    layout.ordered_off = off;
    off += resolver_arch22_align64(hash_size * sizeof(int16_t));
    layout.bitmap_off = off;
    off += resolver_arch22_align64(((hot + 255ULL) / 256ULL) * 32ULL);
    layout.p2_hits_off = off;
    off += resolver_arch22_align64(hot * sizeof(int32_t));
    layout.p3_evict_off = off;
    off += resolver_arch22_align64(hot * sizeof(int16_t));
    layout.p3_hits_off = off;
    off += resolver_arch22_align64(hot * sizeof(int16_t));
    layout.meta_off = off;
    off += resolver_arch22_coop_meta_bytes(aiv_num);
    layout.stride_bytes = off;
    return layout;
}

HISPARSE_ARCH22_LAYOUT uint64_t resolver_arch22_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t lower = union_rows + 1;
    uint64_t upper = 1;
    while (upper <= union_rows) upper <<= 1;
    // Grow power-of-2 hash table toward <= 25% load (and covering hot when UB permits)
    // while preserving kResolverArch22PreferredExtraWords for vectorized kernels.
    const uint64_t preferred_extra_bytes = kResolverArch22PreferredExtraWords * sizeof(int32_t);
    const uint64_t target_load = union_rows <= (kResolverArch22MaxHashSize / 4)
        ? union_rows * 4 : kResolverArch22MaxHashSize;
    const uint64_t target_hash = target_load > hot ? target_load : hot;
    const uint64_t max_auto_hash = target_hash < kResolverArch22MaxHashSize
        ? target_hash : kResolverArch22MaxHashSize;
    while ((upper << 1) <= max_auto_hash &&
           resolver_arch22_scratch_bytes(hot, upper << 1) + preferred_extra_bytes <= ub_budget) {
        upper <<= 1;
    }
    // The caller already validated that lower fits; keep the largest usable hash.
    while (lower < upper) {
        const uint64_t middle = (lower + upper + 1) / 2;
        if (resolver_arch22_scratch_bytes(hot, middle) <= ub_budget) {
            lower = middle;
        } else {
            upper = middle - 1;
        }
    }
    return lower;
}
#undef HISPARSE_ARCH22_LAYOUT
}  // namespace vllm_ascend::hisparse
