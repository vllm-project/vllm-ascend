#pragma once
#include "qlih_parallel.h"

namespace qlih {
constexpr int ROW_TOTAL = TOPK + 2 * (TOPK / WARP) + WARPS + 1;
constexpr int KEY_START = 2304;
constexpr int PAGE_TABLE = KEY_START + 4 * TOPK;
constexpr int PAGE_LIMIT = 2048;
static_assert(ROW_TOTAL < KEY_START);

// A 17-bit id leaves 15 bits for the speculative forward-map value.
constexpr uint32_t PACKED_SLOTS = 1U << 14;
constexpr int SLOT_SHIFT = 17;
constexpr uint32_t SOURCE_MASK = (1U << SLOT_SHIFT) - 1U;
constexpr uint32_t SLOT_MISS = 0x7ffeU;
constexpr uint32_t SLOT_INVALID = 0x7ffdU;
static_assert(PACKED_SLOTS <= SLOT_INVALID && SLOT_INVALID < SLOT_MISS);
static_assert(SLOT_MISS < (1U << (32 - SLOT_SHIFT)) - 1U); // -1 is padding.

__simt_callee__ inline int UnpackId(int payload, bool packed)
{
    return packed && payload != -1 ? int(uint32_t(payload) & SOURCE_MASK) : payload;
}

// Final TopK is still in UB. Keep retrieval order for every non-miss,
// including the -1 padding. Resident entries ignore any prefetched slot.
template<bool Packed>
__simt_vf__ __launch_bounds__(LANES) inline void Classify(
    __ubuf__ int *work, __ubuf__ const int *ids,
    __gm__ const int *resident, __gm__ const int *pool,
    __gm__ int *src, __gm__ int *dst, __gm__ int *missCount,
    int kvBlock, int nullBlock, int first, int pages, __gm__ int *protection, int words)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + TOPK);
    auto offsets = work + TOPK + TOPK / WARP;
    auto keys = reinterpret_cast<__ubuf__ float *>(work + KEY_START);
    // A route has unique ids and the source-to-slot map is injective.
    // The byte flags are private to this route and die before key sorting.
    static_assert(PLAN == 4 * TOPK * sizeof(float));
    auto seen = reinterpret_cast<__ubuf__ uint8_t *>(keys);
    for (int i = tid; i < words * 8; i += LANES) work[KEY_START + i] = 0;
    if (!tid) work[ROW_TOTAL + 1] = 0;
    asc_syncthreads();
    for (int i = tid; i < TOPK; i += LANES) {
        const int id = UnpackId(ids[i], Packed);
        int slot = -1;
        const int page = kvBlock == 128 ? id >> 7 : id / kvBlock;
        if (id >= 0 && (pages <= PAGE_LIMIT ? work[PAGE_TABLE + page] :
                        L2Load(resident + page)) == nullBlock) {
            if constexpr (Packed) {
                const uint32_t tag = uint32_t(ids[i]) >> SLOT_SHIFT;
                slot = tag == SLOT_MISS ? EMPTY : int(tag);
            } else {
                slot = first ? EMPTY : L2Load(pool + id);
            }
            // -1 is reserved for resident and padding. Do not allow a bad
            // forward entry to masquerade as resident in the plan validator.
            if (slot == -1) slot = -2;
            if (slot >= 0 && slot < words * 32) seen[slot] = 1;
            else if (slot != EMPTY) asc_atomic_or(work + ROW_TOTAL + 1, 1);
        }
        work[i] = slot;
        uint32_t mask = asc_ballot(int(slot == EMPTY));
        if (!(tid & 31)) masks[i / WARP] = mask;
    }
    asc_syncthreads();
    for (int i = tid; i < words; i += LANES) {
        uint32_t mask = 0;
        for (int j = 0; j < 8; ++j) {
            // Four little-endian bytes, each 0 or 1, become four bits.
            uint32_t bytes = work[KEY_START + i * 8 + j];
            mask |= ((bytes * 0x01020408U) >> 24) << (4 * j);
        }
        L2Store(protection + i, static_cast<int>(mask));
    }
    if (!tid) L2Store(protection + words, work[ROW_TOTAL + 1]);
    int n = ScanMasks(masks, offsets, TOPK / WARP, offsets + TOPK / WARP);
    if (!tid) {
        work[ROW_TOTAL] = n;
        L2Store(missCount, n);
    }
    for (int i = tid; i < TOPK; i += LANES) {
        const int id = UnpackId(ids[i], Packed);
        int rank = MaskRank(masks, offsets, i);
        if (work[i] == EMPTY) {
            // Negative keys sort in ascending source order. All ids fit
            // exactly in float, no score or route bits share this word.
            keys[rank] = -static_cast<float>(id + 1);
        } else {
            int out = n + i - rank;
            L2Store(src + out, id);
            L2Store(dst + out, work[i]);
        }
    }
    // Pad only the next sort bucket. Sort32 payload data is discarded.
    int end = n <= 512 ? ((n + 127) & ~127) : (n <= 1024 ? 1024 : 2048);
    for (int i = n + tid; i < 2 * end; i += LANES) keys[i] = -1.0e30F;
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(LANES) inline void EmitMisses(
    __ubuf__ const float *pairs, __gm__ int *src, __gm__ int *dst, int n)
{
    for (int i = threadIdx.x; i < n; i += LANES) {
        L2Store(src + i, -static_cast<int>(pairs[2 * i]) - 1);
        L2Store(dst + i, -1);
    }
    asc_threadfence();
}
} // namespace qlih
