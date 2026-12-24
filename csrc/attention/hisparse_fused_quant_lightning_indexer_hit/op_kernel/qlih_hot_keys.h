#pragma once
#include "qlih_parallel.h"

namespace qlih {
constexpr int HOT_LIMIT = 16384;
constexpr int MASK_START = HOT_LIMIT;
constexpr int HOT_START = 24576;
static_assert(HOT_LIMIT / WARP <= LANES);
static_assert(HOT_LIMIT >= MAX_ROUTES * TOPK);
static_assert(MASK_START + MAX_ROUTES * ((BIT_WORDS + 8) & ~7) <= HOT_START);
static_assert((PLAN - HOT_START) * sizeof(int) == HOT_LIMIT * sizeof(uint16_t));

// During TopK merge, four AIVs merge rows and one prepares the plan.
// Each remaining reader covers two slot tiles. A fifth AIC makes two
// more readers available without taking any AIV away from the merge.
constexpr uint32_t EARLY_TILE_WORDS = 2 * LANES / WARP;

__aicore__ inline uint32_t EarlyReaders(uint32_t cores, uint32_t active, uint32_t words)
{
    constexpr uint32_t base = 2 * 4 - MAX_ROUTES - 1;
    constexpr uint32_t wide = 2 * 5 - MAX_ROUTES - 1;
    // Leave at least half of the slots for the hit-filtered pass.
    if (cores >= 5 * active && cores < 6 * active && words >= 2 * wide * EARLY_TILE_WORDS) return wide;
    return words >= base * EARLY_TILE_WORDS ? base : 0;
}

__simt_callee__ inline uint16_t SlotScore(
    __gm__ const uint16_t *scores, int stride, int src, int length, int q)
{
    uint16_t m = 65535;
    if (src <= length - q) m = L2Load(scores + src);
    if (q >= 2 && src <= length - q + 1) {
        uint16_t v = L2Load(scores + stride + src);
        m = m < v ? m : v;
    }
    if (q >= 3 && src <= length - q + 2) {
        uint16_t v = L2Load(scores + 2 * stride + src);
        m = m < v ? m : v;
    }
    if (q >= 4) {
        uint16_t v = L2Load(scores + 3 * stride + src);
        m = m < v ? m : v;
    }
    return m;
}

// Score stores have all completed at the first SyncAll. Speculate on
// a bounded prefix of the old slots; FE consumes only those still unprotected.
__simt_vf__ __launch_bounds__(LANES) inline void EarlyScore(
    __gm__ const int *reverse, __gm__ const uint16_t *scores, __gm__ uint16_t *packed,
    int slots, int stride, int length, int q, int part, int parts)
{
    for (int i = part * LANES + threadIdx.x; i < slots; i += parts * LANES) {
        const int src = L2Load(reverse + i);
        if (src < 0 || src >= length) continue;
        L2Store(packed + i, SlotScore(scores, stride, src, length, q));
    }
    asc_threadfence();
}

#ifndef QLIH_HOST_TEST
// One AIV owns all eligible slots for a request. Pull bounded tiles of
// all four full score rows with MTE2 and gather locally. No cross-AIV
// scratch or change to the shared full-score representation is needed.
constexpr uint32_t DMA_MAX_SLOTS = 12U * 1024U;
constexpr uint32_t DMA_SCORE_TILE = 18U * 1024U;
constexpr uint32_t DMA_RESULT = DMA_MAX_SLOTS * 2U;
constexpr uint32_t DMA_SCORES = DMA_RESULT + DMA_MAX_SLOTS;
static_assert((DMA_SCORES + 4U * DMA_SCORE_TILE) * sizeof(uint16_t) <= UB_BYTES);

__simd_vf__ inline void GatherScoreTile(
    __ubuf__ uint32_t *reverse, __ubuf__ uint16_t *scores, __ubuf__ uint16_t *packed,
    uint32_t slots, uint32_t first, uint16_t n, uint16_t n0, uint16_t n1, uint16_t n2)
{
    using namespace AscendC::MicroAPI;
    auto all32 = CreateMask<uint32_t, MaskPattern::ALL>();
    auto all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint32_t> origin;
    Duplicate(origin, first);
    RegTensor<uint16_t> zero, maximum;
    Duplicate(zero, static_cast<uint16_t>(0U));
    Duplicate(maximum, static_cast<uint16_t>(65535U));
    for (uint16_t k = 0; k < slots / VECTOR_U16_LANES; ++k) {
        RegTensor<uint32_t> left, right;
        LoadAlign<uint32_t>(left, reverse + k * VECTOR_U16_LANES);
        LoadAlign<uint32_t>(right, reverse + k * VECTOR_U16_LANES + VECTOR_U32_LANES);
        Sub(left, left, origin, all32);
        Sub(right, right, origin, all32);
        // Split only *after* 32-bit subtraction. Negative entries and
        // sources in another 64K window must never alias this tile.
        RegTensor<uint16_t> low, high, index;
        DeInterleave(low, high, reinterpret_cast<RegTensor<uint16_t> &>(left),
            reinterpret_cast<RegTensor<uint16_t> &>(right));
        MaskReg same, valid;
        Compare<uint16_t, AscendC::CMPMODE::EQ>(same, high, zero, all16);
        Compares<uint16_t, AscendC::CMPMODE::LT>(valid, low, n, same);
        Select(index, low, zero, valid);
        RegTensor<uint16_t> a, b, c, d;
        MaskReg m0, m1, m2;
        Compares<uint16_t, AscendC::CMPMODE::LT>(m0, index, n0, valid);
        Compares<uint16_t, AscendC::CMPMODE::LT>(m1, index, n1, valid);
        Compares<uint16_t, AscendC::CMPMODE::LT>(m2, index, n2, valid);
        Gather(a, scores, index, m0);
        Gather(b, scores + DMA_SCORE_TILE, index, m1);
        Gather(c, scores + 2 * DMA_SCORE_TILE, index, m2);
        Gather(d, scores + 3 * DMA_SCORE_TILE, index, valid);
        Select(a, a, maximum, m0);
        Select(b, b, maximum, m1);
        Select(c, c, maximum, m2);
        Min(a, a, b, all16);
        Min(c, c, d, all16);
        Min(a, a, c, all16);
        StoreAlign<uint16_t>(packed + k * VECTOR_U16_LANES, a, valid);
    }
}

#endif

// Each worker owns disjoint slot words. Skip every hit from any current
// route and compact remaining slot indices before the indirect loads.
// Allocated destinations also become protected before FE consumes this
// buffer. Therefore every slot FE reads retains its old reverse mapping.
// Only FE samples, estimates the threshold and chooses candidates.
__simt_vf__ __launch_bounds__(LANES) inline void StageScore(
    __ubuf__ int *scratch, __gm__ const int *reverse, __gm__ const uint16_t *scores, __gm__ uint16_t *packed,
    __gm__ const int *masks, int words, int stride, int length, int q, int part, int parts)
{
    int pitch = (words + 8) & ~7;
    const int tid = threadIdx.x;
    int word = part + tid * parts;
    uint32_t eligible = 0;
    if (word < words) {
        uint32_t mask = L2Load(masks + word);
        if (q >= 2) mask |= L2Load(masks + word + pitch);
        if (q >= 3) mask |= L2Load(masks + word + 2 * pitch);
        if (q == 4) mask |= L2Load(masks + word + 3 * pitch);
        eligible = ~mask;
    }
    int total = 0;
    int j = Prefix(__popc(eligible), scratch + HOT_LIMIT, total);
    while (eligible) {
        uint32_t bit = eligible & (0U - eligible);
        scratch[j++] = word * 32 + __popc(bit - 1U);
        eligible &= eligible - 1U;
    }
    asc_syncthreads();
    for (int k = tid; k < total; k += LANES) {
        const int i = scratch[k];
        const int src = L2Load(reverse + i);
        if (src < 0 || src >= length) continue;
        L2Store(packed + i, SlotScore(scores, stride, src, length, q));
    }
    asc_threadfence();
}
} // namespace qlih
