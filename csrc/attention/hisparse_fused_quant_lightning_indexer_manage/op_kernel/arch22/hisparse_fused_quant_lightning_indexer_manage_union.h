#ifndef HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_UNION_H
#define HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_UNION_H

#include "../lim_incremental.h"
#include "kernel_operator.h"
#include "hisparse_fused_quant_lightning_indexer_manage_common.h"
#include "hisparse_fused_quant_lightning_indexer_manage_constants.h"
#include "hisparse_fused_quant_lightning_indexer_manage_vector.h"
#include "hisparse_fused_quant_lightning_indexer_manage_workspace.h"

namespace MtpC8Union {
using namespace AscendC;

constexpr uint32_t ROUTES = 4U;
constexpr uint32_t LOCAL_MAX_ROUTES = 7U;
constexpr uint32_t MAX_ROUTES = HisparseLIMQuantConfig::MAX_ROUTES;
constexpr uint32_t TOPK = HisparseLIMQuantConfig::TOPK;
constexpr uint32_t MISS_CAPACITY = HisparseLIMQuantConfig::MISS_CAPACITY;
constexpr uint32_t MAX_CACHE_TOKENS = HisparseLIMQuantConfig::MAX_CACHE_TOKENS;
constexpr uint32_t PAIR_WORDS = TOPK * 2U;
constexpr uint32_t CAPACITY = ROUTES * TOPK;
// Keep the mature victim payload codec separate from the logical source-ID
// codec. The payload remains [slot:15 | source_low17]; long steady eviction
// carries source_high4 in the sort-key tag while union keys use the full ID.
constexpr uint32_t PACKED_SOURCE_BITS = LIMtpC8ServiceVec::PACKED_SOURCE_BITS;
constexpr uint32_t PACKED_SOURCE_MASK = LIMtpC8ServiceVec::PACKED_SOURCE_MASK;
constexpr uint32_t LONG_SOURCE_BITS = LIMtpC8ServiceVec::LONG_SOURCE_BITS;
constexpr uint32_t LONG_SOURCE_MASK = LIMtpC8ServiceVec::LONG_SOURCE_MASK;
constexpr int32_t INVALID_CACHE_SLOT = static_cast<int32_t>(0x80000000U);
constexpr uint32_t MISS_KEY_BASE_BITS = 0x40000000U;
constexpr uint32_t EVICT_CHUNK = 512U;
constexpr uint32_t EVICT_PAIR_WORDS = EVICT_CHUNK * 2U;
constexpr uint32_t EVICT_SORT_REPEATS = EVICT_CHUNK / 32U;
// AscendC compare masks must own an aligned vector-work region.  Keep the
// same full-chunk spacing as the mature single-query LIM implementation;
// packing the uint8 view down to its logical byte count aliases the following
// invalid-key and Sort32 work tensors on device.
constexpr uint32_t EVICT_MASK_WORK_FLOATS = EVICT_CHUNK;
constexpr uint32_t EVICT_SCRATCH_FLOATS = EVICT_CHUNK * 12U;
constexpr uint32_t GENERAL_EVICT_SCRATCH_FLOATS =
    EVICT_CHUNK * (MAX_ROUTES + 8U);
constexpr uint32_t THRESHOLD_STRIDE = 8U;
constexpr uint32_t ROUTE_COUNT_STRIDE = 8U;
constexpr int32_t ROUTE_COUNTS_FROM_WORKSPACE = -1;
constexpr uint32_t ROUTE_POSITION_BITS = 11U;
constexpr uint32_t ROUTE_POSITION_MASK = (1U << ROUTE_POSITION_BITS) - 1U;
constexpr uint32_t OCCURRENCE_ROUTE_BITS = 4U;
constexpr uint32_t OCCURRENCE_ROUTE_MASK =
    (1U << OCCURRENCE_ROUTE_BITS) - 1U;
constexpr uint32_t OCCURRENCE_UNION_SHIFT =
    ROUTE_POSITION_BITS + OCCURRENCE_ROUTE_BITS;
// Leave 1 KiB of UB headroom for pipe bookkeeping.  The steady path is far
// below this limit; an all-four-routes-miss boundary falls back to the proven
// source join instead of allocating the full 192-KiB UB capacity.
constexpr uint32_t OCCURRENCE_CAPACITY = CAPACITY - 256U;
// The compact destination publication shares the expanded union UB layout.
// Keep it within the same 4096-occurrence contract as SortAll; beyond this
// boundary route-row publication can overwrite unionSources[4096].  Larger
// unions remain in this generalized function and use its exact source join.
constexpr uint32_t OCCURRENCE_FAST_CAPACITY = TOPK * 2U;
constexpr uint32_t MIXED_RESERVED_SLOT_WORDS = (MAX_CACHE_TOKENS + 31U) / 32U;
static_assert(OCCURRENCE_FAST_CAPACITY + MIXED_RESERVED_SLOT_WORDS <= OCCURRENCE_CAPACITY,
              "mixed miss positions and victim reservations must fit occurrenceBuf");
constexpr uint32_t GENERAL_SORT_CAPACITY = TOPK * 2U;
constexpr uint32_t GENERAL_ROUTE_ALIGN = 8U;
constexpr uint32_t FIRST_DECODE_LIST_CAPACITY = CAPACITY * 2U;
// First decode can keep eight complete TopK rows in the existing 16K pair
// buffers.  Keep this limit independent from LOCAL_MAX_ROUTES: the steady
// occurrence path still needs its seven-route alignment headroom.
constexpr uint32_t LOCAL_FIRST_DECODE_ROUTES = 8U;
constexpr uint32_t LOCAL_FIRST_DECODE_MAX =
    LOCAL_FIRST_DECODE_ROUTES * TOPK;
// DataCopyPad's block length is uint16 bytes.  Q1-Q7 retain their proven
// single-DMA publication; the exact Q8 list is 65536 bytes and is chunked.
constexpr uint32_t FIRST_DECODE_SINGLE_DMA_MAX = 16256U;
constexpr uint32_t FIRST_DECODE_CLEAR_CHUNK = CAPACITY;
// Arange has a proven 4096-element vector form in the -3 identity path.
// Keep first-decode destination publication within that form: cache budgets
// can be 8192--16256, while a single large Arange does not reliably publish
// the complete identity range on the target platform.
constexpr uint32_t FIRST_DECODE_LIST_CHUNK = 4096U;
constexpr uint32_t MIXED_COMMIT_OFFSET = EVICT_PAIR_WORDS;
static_assert(MIXED_COMMIT_OFFSET + 3U * EVICT_CHUNK <= FIRST_DECODE_LIST_CHUNK,
              "mixed commit scratch must stay clear of the accumulator and offload bitmap");
constexpr uint32_t MIXED_VICTIM_CHUNK = 512U;
static_assert(MIXED_VICTIM_CHUNK % LIMtpC8ServiceVec::B32_VEC_ELM_NUM == 0U &&
              MIXED_VICTIM_CHUNK <= FIRST_DECODE_LIST_CHUNK &&
              8U * MIXED_VICTIM_CHUNK <= 2U * CAPACITY,
              "mixed victim scan must fit aligned Pool input and vector scratch");
static_assert(FIRST_DECODE_LIST_CHUNK + MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS <= CAPACITY,
              "mixed Pool scan and bitmap window must fit unionSourceBuf");
static_assert(GENERAL_SORT_CAPACITY <= OCCURRENCE_CAPACITY,
              "sorted generalized misses must fit occurrenceBuf");
static_assert(LOCAL_MAX_ROUTES * (TOPK + GENERAL_ROUTE_ALIGN - 1U) <=
                  CAPACITY * 2U,
              "local generalized route prefixes must fit pairInBuf");
static_assert(TOPK == (1U << ROUTE_POSITION_BITS),
              "route position encoding must cover one TopK row");
static_assert(MAX_ROUTES <= (1U << OCCURRENCE_ROUTE_BITS),
              "occurrence route encoding must cover every MTP route");
static_assert(LOCAL_MAX_ROUTES * TOPK <= CAPACITY * 2U,
              "local generalized TopK rows must fit pairInBuf");
static_assert(LOCAL_FIRST_DECODE_MAX <= FIRST_DECODE_LIST_CAPACITY,
              "maximum first-decode cache budget must fit pair buffers");
static_assert(LOCAL_FIRST_DECODE_ROUTES * TOPK <=
                  FIRST_DECODE_LIST_CAPACITY,
              "local first-decode TopK rows must fit pair buffers");
static_assert(FIRST_DECODE_SINGLE_DMA_MAX * sizeof(int32_t) <= 65535U,
              "single-DMA first-decode source list must fit block length");
static_assert(FIRST_DECODE_CLEAR_CHUNK * sizeof(int32_t) <= 65535U,
              "first-decode clear chunk must fit one DataCopyPad block");
static_assert(FIRST_DECODE_LIST_CHUNK * 2U <= CAPACITY,
              "first-decode identity base and values must fit unionSourceBuf");
static_assert(EVICT_PAIR_WORDS + GENERAL_EVICT_SCRATCH_FLOATS +
                      EVICT_PAIR_WORDS <=
                  CAPACITY * 2U,
              "generalized eviction scratch must fit pairInBuf");
// Sort32/MrgSort do not provide a useful ordering guarantee for infinities.
// Keep a wide finite gap between the invalid key and the scan stop threshold.
constexpr float INVALID_EVICT_KEY = -1.0e20F;
constexpr float EVICT_STOP_KEY = -5.0e19F;
constexpr uint32_t SOURCE_TAG_MASK = (1U << LIMtpC8ServiceVec::INDEX_HIGH_BITS) - 1U;

__aicore__ inline uint32_t SourceMaskForLength(uint32_t length)
{
    return length > (1U << PACKED_SOURCE_BITS)
        ? LONG_SOURCE_MASK
        : PACKED_SOURCE_MASK;
}

__aicore__ inline int32_t MissKeyDecodeBase(uint32_t sourceMask)
{
    return static_cast<int32_t>(MISS_KEY_BASE_BITS + sourceMask);
}

__aicore__ inline uint32_t MissSortLength(uint32_t entries)
{
    constexpr uint32_t buckets[] = {128U, 256U, 384U, 512U, 1024U, 2048U};
    for (const uint32_t bucket : buckets) {
        if (entries <= bucket) {
            return bucket;
        }
    }
    return GENERAL_SORT_CAPACITY;
}

__aicore__ inline bool UseCompactOccurrenceMap(uint32_t total)
{
    return total <= OCCURRENCE_FAST_CAPACITY;
}

// The hardware sort pair payload has the same 17-bit source-ID contract as
// the LI TopK payload.  For a 21-bit source, retain the low 17 bits there and
// place the four high bits in otherwise insignificant low bits of the sort
// key.  EVICT_CHUNK divides 2^17, so every candidate chunk has one shared
// high-bit value.  This is the eviction equivalent of LIVectorMtpC8::TagLongIndex.
__aicore__ inline void TagLongEvictSource(
    LocalTensor<float> key, uint32_t sourceBase, uint32_t count)
{
    LocalTensor<uint32_t> keyBits = key.ReinterpretCast<uint32_t>();
    ShiftRight(keyBits, keyBits, LIMtpC8ServiceVec::SCORE_TAG_CLEAR_SHIFT, count);
    PipeBarrier<PIPE_V>();
    ShiftLeft(keyBits, keyBits, LIMtpC8ServiceVec::SCORE_TAG_CLEAR_SHIFT, count);
    PipeBarrier<PIPE_V>();
    Adds(keyBits.ReinterpretCast<int32_t>(), keyBits.ReinterpretCast<int32_t>(),
         static_cast<int32_t>(
             (sourceBase >> PACKED_SOURCE_BITS) &
             ((1U << LIMtpC8ServiceVec::INDEX_HIGH_BITS) - 1U)),
         count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline uint32_t DecodeLongEvictSource(uint32_t keyBits,
                                                   uint32_t payload)
{
    const uint32_t high =
        (keyBits & ((1U << LIMtpC8ServiceVec::INDEX_HIGH_BITS) - 1U)) <<
        PACKED_SOURCE_BITS;
    return high | (payload & PACKED_SOURCE_MASK);
}

// LI thresholds contain source_high4 while scoreScratch contains raw scores.
// Comparing the raw scores directly can select a TopK token as a victim.
// In a streaming scan that can also reclaim a slot assigned earlier in the
// same call. Bound the raw cutoff bucket before testing for protection.
__aicore__ inline float ProtectionThresholdBound(float threshold,
                                                bool longSource,
                                                bool upper)
{
    if (!longSource) {
        return threshold;
    }
    union {
        float value;
        uint32_t bits;
    } score;
    score.value = threshold;
    const bool negative = (score.bits & 0x80000000U) != 0U;
    score.bits = (score.bits & ~SOURCE_TAG_MASK) |
                 ((negative != upper) ? SOURCE_TAG_MASK : 0U);
    return score.value;
}

// A 512-token victim chunk has one source_high4 value. In the cutoff's raw
// score bucket, that tag either wins/ties the LI key or loses for every lane.
// A losing chunk need protect only scores above the bucket, rather than
// sending every bucket member through the scalar tie fallback. The aggregate
// score still ranks legal victims without any cutoff adjustment.
__aicore__ inline float ProtectionThresholdForChunk(float threshold,
                                                   bool longSource,
                                                   uint32_t sourceStart)
{
    if (!longSource) return threshold;
    static_assert((1U << PACKED_SOURCE_BITS) % EVICT_CHUNK == 0U,
                  "victim chunks must not cross a source-high boundary");
    union {
        float value;
        uint32_t bits;
    } score;
    score.value = threshold;
    const uint32_t magnitude = score.bits & 0x7fffffffU;
    const uint32_t bucket = score.bits & ~SOURCE_TAG_MASK;
    // Retain conservative protection for zero/subnormal/nonfinite cutoffs.
    // The top finite positive bucket also cannot advance without reaching inf.
    if (magnitude < 0x00800000U || magnitude >= 0x7f800000U ||
        bucket == (0x7f7fffffU & ~SOURCE_TAG_MASK)) {
        return ProtectionThresholdBound(threshold, longSource, false);
    }
    const uint32_t sourceHigh = sourceStart >> PACKED_SOURCE_BITS;
    const uint32_t cutoffHigh = score.bits & SOURCE_TAG_MASK;
    const bool negative = (score.bits & 0x80000000U) != 0U;
    const bool winsOrTies = negative ? sourceHigh <= cutoffHigh : sourceHigh >= cutoffHigh;
    if (winsOrTies) return ProtectionThresholdBound(threshold, longSource, false);
    // Next representable float above the raw bucket's numerical upper bound.
    score.bits = negative ? bucket - 1U : bucket + SOURCE_TAG_MASK + 1U;
    return score.value;
}

template <HardEvent event>
__aicore__ inline void Sync(HardEvent e)
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(e));
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

class MtpC8MissUnion {
public:
    __aicore__ inline void Init(GM_ADDR pair0, GM_ADDR pair1,
                                GM_ADDR candidateLengths, GM_ADDR actualSeqLengthsQuery,
                                GM_ADDR actualSeqLengthsKey, GM_ADDR requestState, GM_ADDR offloadBitmap,
                                GM_ADDR offloadStarts,
                                GM_ADDR cacheSlots,
                                GM_ADDR cacheTokens, GM_ADDR reqEntries,
                                GM_ADDR scoreScratch, GM_ADDR thresholdScratch,
                                GM_ADDR routeMissCounts,
                                GM_ADDR missSources, GM_ADDR missDestinations,
                                GM_ADDR counts, GM_ADDR topkSources,
                                GM_ADDR topkDestinations,
                                GM_ADDR topkMissCounts,
                                uint32_t batch, uint32_t totalQueries,
                                uint32_t scoreCapacity, uint32_t poolCapacity,
                                uint32_t cacheCapacity, uint32_t kvBlockSize,
                                TPipe *pipe)
    {
        pair0Gm.SetGlobalBuffer((__gm__ float *)pair0);
        pair1Gm.SetGlobalBuffer((__gm__ float *)pair1);
        candidateLengthsGm.SetGlobalBuffer((__gm__ int32_t *)candidateLengths);
        actualSeqLengthsQueryGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQuery);
        actualSeqLengthsKeyGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsKey);
        requestStateGm.SetGlobalBuffer((__gm__ int32_t *)requestState);
        offloadBitmapGm.SetGlobalBuffer((__gm__ uint32_t *)offloadBitmap);
        offloadStartsGm.SetGlobalBuffer((__gm__ uint32_t *)offloadStarts);
        cacheSlotsGm.SetGlobalBuffer((__gm__ int32_t *)cacheSlots);
        cacheTokensGm.SetGlobalBuffer((__gm__ int32_t *)cacheTokens);
        reqEntriesGm.SetGlobalBuffer((__gm__ int32_t *)reqEntries);
        scoreScratchGm.SetGlobalBuffer((__gm__ float *)scoreScratch);
        thresholdScratchGm.SetGlobalBuffer((__gm__ float *)thresholdScratch);
        routeMissCountsGm.SetGlobalBuffer((__gm__ int32_t *)routeMissCounts);
        missSourcesGm.SetGlobalBuffer((__gm__ int32_t *)missSources);
        missDestinationsGm.SetGlobalBuffer((__gm__ int32_t *)missDestinations);
        countsGm.SetGlobalBuffer((__gm__ int32_t *)counts);
        topkSourcesGm.SetGlobalBuffer((__gm__ int32_t *)topkSources);
        topkDestinationsGm.SetGlobalBuffer((__gm__ int32_t *)topkDestinations);
        topkMissCountsGm.SetGlobalBuffer((__gm__ int32_t *)topkMissCounts);
        batchSize = batch;
        tSize = totalQueries;
        // stride 必须与生产者 (service_vector scoreStride_ = align(s2Size, s2BaseSize))
        // 逐字节一致。s2=512 时代 align512 == EVICT_CHUNK 对齐恰好相等; s2=2048 后
        // 按 EVICT_CHUNK(512) 对齐会在 s2Size 非 2048 整倍时每 route 漂移
        // (writer−reader)/route, 驱逐 margin 读错行→topk 成员被误逐
        // (2026-09-10 L=264192 实测: route0 干净、route r 漂移 1536*r 个 float)。
        scoreStride = ((scoreCapacity + MtpC8Workspace::S2_BASE_SIZE - 1U) /
                       MtpC8Workspace::S2_BASE_SIZE) * MtpC8Workspace::S2_BASE_SIZE;
        sourceCapacity = cacheCapacity;
        poolSize = poolCapacity;
        bitmapStride = MtpC8Workspace::OffloadBitmapStride(sourceCapacity, kvBlockSize);
        kvBlockShift = 63U - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(kvBlockSize));
        pipe->InitBuffer(pairInBuf, CAPACITY * 2U * sizeof(float));
        pipe->InitBuffer(pairOutBuf, CAPACITY * 2U * sizeof(float));
        pipe->InitBuffer(unionSourceBuf, CAPACITY * sizeof(int32_t));
        // This buffer holds route counts during request setup, then becomes the
        // packed (union index, route, route position) occurrence map.  Sharing
        // it keeps total UB use within the 192-KiB C220 limit.
        pipe->InitBuffer(occurrenceBuf,
                         OCCURRENCE_CAPACITY * sizeof(uint32_t));
    }

    __aicore__ inline void Process(uint32_t first, uint32_t stride)
    {
        for (uint32_t batch = first; batch < batchSize; batch += stride) {
            ProcessBatch(batch);
        }
    }

private:
    // Match the mature Q=4 publication scheme: every request owner uses MTE3
    // to write its disjoint count cells directly.  This avoids scalar-cache
    // line sharing and removes the kernel-wide post-union finalizer.
    __aicore__ inline void PublishCounts(uint32_t batch, uint32_t queryStart,
                                         uint32_t queryEnd,
                                         int32_t requestCount,
                                         int32_t fixedRouteCount)
    {
        LocalTensor<int32_t> values =
            occurrenceBuf.Get<uint32_t>().ReinterpretCast<int32_t>();
        values.SetValue(0U, requestCount);
        const bool validRange = queryEnd > queryStart && queryStart < tSize &&
                                queryEnd <= tSize;
        const uint32_t routes = validRange ? queryEnd - queryStart : 0U;
        for (uint32_t route = 0U; route < routes; ++route) {
            int32_t value = fixedRouteCount;
            if (fixedRouteCount == ROUTE_COUNTS_FROM_WORKSPACE) {
                value = routeMissCountsGm.GetValue(
                    static_cast<uint64_t>(queryStart + route) *
                    ROUTE_COUNT_STRIDE);
                if (value < 0 || value > static_cast<int32_t>(TOPK)) {
                    value = 0;
                }
            }
            values.SetValue(ROUTE_COUNT_STRIDE + route, value);
        }
        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(countsGm[batch], values,
                    {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        if (routes != 0U) {
            DataCopyPad(
                topkMissCountsGm[queryStart], values[ROUTE_COUNT_STRIDE],
                {1, static_cast<uint16_t>(routes * sizeof(int32_t)), 0, 0});
        }
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline bool RouteContains(uint32_t route, int32_t source, uint32_t valid = TOPK)
    {
        int32_t splitValue = routeMissCountsGm.GetValue(
            static_cast<uint64_t>(route) * ROUTE_COUNT_STRIDE);
        uint32_t split = splitValue >= 0 && splitValue <= static_cast<int32_t>(valid)
            ? static_cast<uint32_t>(splitValue) : 0U;
        const uint64_t base = static_cast<uint64_t>(route) * TOPK;
        const uint32_t starts[2] = {0U, split};
        const uint32_t ends[2] = {split, valid};
        for (uint32_t part = 0U; part < 2U; ++part) {
            uint32_t low = starts[part];
            uint32_t high = ends[part];
            while (low < high) {
                const uint32_t middle = (low + high) >> 1U;
                if (topkSourcesGm.GetValue(base + middle) < source) low = middle + 1U;
                else high = middle;
            }
            if (low < ends[part] && topkSourcesGm.GetValue(base + low) == source) return true;
        }
        return false;
    }

    __aicore__ inline bool TopkContains(uint32_t queryStart,
                                        uint32_t queryEnd,
                                        int32_t source)
    {
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            if (RouteContains(route, source)) return true;
        }
        return false;
    }

    // On first fill the sorted miss prefixes contain all selected offloaded IDs.
    // The resident hit suffix does not participate in the fill union.
    // Keeping union construction separate lets Q9-Q14 invoke this same
    // proven operation for two route groups without changing steady state.
    __aicore__ inline bool BuildFirstDecodeUnion(
        uint32_t queryStart, uint32_t queryEnd, uint32_t offloadEnd,
        LocalTensor<int32_t> routeSources,
        LocalTensor<int32_t> unionSources, uint32_t &unionCount)
    {
        const uint32_t routes = queryEnd - queryStart;
        if (routes == 0U || routes > LOCAL_FIRST_DECODE_ROUTES) {
            return false;
        }
        uint32_t cursors[MAX_ROUTES] = {0U};
        uint32_t ends[MAX_ROUTES] = {0U};

        for (uint32_t route = 0U; route < routes; ++route) {
            const int32_t splitValue = routeMissCountsGm.GetValue(
                static_cast<uint64_t>(queryStart + route) *
                ROUTE_COUNT_STRIDE);
            if (splitValue < 0 || splitValue > static_cast<int32_t>(TOPK)) {
                return false;
            }
            const uint32_t split = static_cast<uint32_t>(splitValue);
            const uint32_t rowBase = route * TOPK;
            cursors[route] = rowBase;
            ends[route] = rowBase + split;
            if (split == 0U) {
                continue;
            }
            DataCopyPad(
                routeSources[rowBase],
                topkSourcesGm[
                    static_cast<uint64_t>(queryStart + route) * TOPK],
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(split * sizeof(int32_t)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);

        unionCount = 0U;
        while (true) {
            int32_t nextSource = INT32_MAX;
            for (uint32_t segment = 0U; segment < routes; ++segment) {
                if (cursors[segment] >= ends[segment]) continue;
                const int32_t source =
                    routeSources.GetValue(cursors[segment]);
                if (source < 0 || static_cast<uint32_t>(source) < offloadStart ||
                    static_cast<uint32_t>(source) >= offloadEnd) {
                    return false;
                }
                if (source < nextSource) nextSource = source;
            }
            if (nextSource == INT32_MAX) break;
            if (unionCount >= FIRST_DECODE_LIST_CAPACITY) {
                return false;
            }
            unionSources.SetValue(unionCount, nextSource);
            ++unionCount;
            for (uint32_t segment = 0U; segment < routes; ++segment) {
                while (cursors[segment] < ends[segment] &&
                       routeSources.GetValue(cursors[segment]) ==
                           nextSource) {
                    ++cursors[segment];
                }
            }
        }
        return true;
    }

    // The local first-decode path loads all rows once, then appends the
    // lowest non-union source IDs until the resident cache budget is full.
    // No pool row is touched until the complete selection is validated.
    __aicore__ inline bool BuildFirstDecodeSelection(
        uint32_t queryStart, uint32_t queryEnd, uint32_t offloadEnd,
        uint32_t cacheCount, LocalTensor<int32_t> residentSources,
        LocalTensor<int32_t> unionSources, uint32_t &unionCount)
    {
        if (!BuildFirstDecodeUnion(queryStart, queryEnd, offloadEnd,
                                   residentSources, unionSources,
                                   unionCount) ||
            unionCount > cacheCount) {
            return false;
        }

        // pairInBuf is no longer needed as route storage after the union has
        // been materialized in pairOutBuf, so reuse it for the complete
        // resident source list.
        for (uint32_t index = 0U; index < unionCount; ++index) {
            residentSources.SetValue(index, unionSources.GetValue(index));
        }
        uint32_t unionCursor = 0U;
        uint32_t residentCount = unionCount;
        for (uint32_t source = offloadStart;
             source < offloadEnd && residentCount < cacheCount; ++source) {
            if (unionCursor < unionCount &&
                unionSources.GetValue(unionCursor) ==
                    static_cast<int32_t>(source)) {
                ++unionCursor;
                continue;
            }
            residentSources.SetValue(residentCount,
                                     static_cast<int32_t>(source));
            ++residentCount;
        }
        return residentCount == cacheCount;
    }

    // Q9-Q14 use the same UB union operation as Q1-Q8, split into an
    // eight-route group and one remaining group.  Only the two already
    // deduplicated group unions are merged through GM, reducing the old
    // per-output scan from up to 28 GM segment heads to one GM head and one
    // UB head.  missDestinations temporarily holds the first group while the
    // merged union is written directly to public missSources.
    __aicore__ inline bool BuildWideMissUnion(
        uint32_t batch, uint32_t queryStart, uint32_t queryEnd,
        uint32_t offloadEnd, uint32_t cacheCount,
        LocalTensor<int32_t> routeSources,
        LocalTensor<int32_t> groupUnion, uint32_t &unionCount)
    {
        const uint32_t routeCount = queryEnd - queryStart;
        if (routeCount <= LOCAL_FIRST_DECODE_ROUTES ||
            routeCount > MAX_ROUTES || cacheCount > MISS_CAPACITY) {
            return false;
        }
        const uint64_t missBase =
            static_cast<uint64_t>(batch) * MISS_CAPACITY;
        const uint32_t groupEnd = queryStart + LOCAL_FIRST_DECODE_ROUTES;
        uint32_t firstCount = 0U;
        if (!BuildFirstDecodeUnion(queryStart, groupEnd, offloadEnd,
                                   routeSources, groupUnion, firstCount)) {
            return false;
        }

        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (uint32_t offset = 0U; offset < firstCount;
             offset += FIRST_DECODE_LIST_CHUNK) {
            const uint32_t valid =
                firstCount - offset < FIRST_DECODE_LIST_CHUNK
                    ? firstCount - offset
                    : FIRST_DECODE_LIST_CHUNK;
            DataCopyPad(
                missDestinationsGm[missBase + offset], groupUnion[offset],
                {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0});
        }
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);

        uint32_t secondCount = 0U;
        if (!BuildFirstDecodeUnion(groupEnd, queryEnd, offloadEnd,
                                   routeSources, groupUnion, secondCount)) {
            return false;
        }

        uint32_t firstCursor = 0U;
        uint32_t secondCursor = 0U;
        uint32_t output = 0U;
        int32_t firstSource = firstCursor < firstCount
            ? missDestinationsGm.GetValue(missBase + firstCursor)
            : INT32_MAX;
        int32_t secondSource = secondCursor < secondCount
            ? groupUnion.GetValue(secondCursor)
            : INT32_MAX;
        while (firstSource != INT32_MAX || secondSource != INT32_MAX) {
            const int32_t source = firstSource < secondSource
                ? firstSource : secondSource;
            if (source < 0 || static_cast<uint32_t>(source) < offloadStart ||
                static_cast<uint32_t>(source) >= offloadEnd ||
                output >= cacheCount || output >= MISS_CAPACITY) {
                return false;
            }
            missSourcesGm.SetValue(missBase + output, source);
            ++output;
            if (firstSource == source) {
                ++firstCursor;
                firstSource = firstCursor < firstCount
                    ? missDestinationsGm.GetValue(missBase + firstCursor)
                    : INT32_MAX;
            }
            if (secondSource == source) {
                ++secondCursor;
                secondSource = secondCursor < secondCount
                    ? groupUnion.GetValue(secondCursor)
                    : INT32_MAX;
            }
        }
        unionCount = output;
        return true;
    }

    __aicore__ inline LocalTensor<uint32_t> LoadMixedBitmap(uint64_t bitmapBase, uint32_t window)
    {
        constexpr uint32_t words = MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS;
        // Mixed victim selection uses only the first chunk of unionSourceBuf.
        auto bitmap = unionSourceBuf.Get<uint32_t>()[FIRST_DECODE_LIST_CHUNK];
        if (bitmapWindow != window) {
            Sync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopy(bitmap, offloadBitmapGm[bitmapBase + window],
                     LIMtpC8Common::Min(words, bitmapStride - window));
            Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            bitmapWindow = window;
        }
        return bitmap;
    }

    __aicore__ inline uint32_t FindMixedBlock(uint64_t bitmapBase, uint32_t begin, uint32_t end, bool offloaded)
    {
        constexpr uint32_t words = MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS;
        constexpr uint32_t blocks = words * 32U;
        while (begin < end) {
            const uint32_t base = begin / blocks * blocks;
            const uint32_t limit = LIMtpC8Common::Min(end - base, blocks);
            auto bitmap = LoadMixedBitmap(bitmapBase, base / 32U);
            const uint32_t next = LIMtpC8Common::FindOffloadBlock(bitmap, begin - base, limit, offloaded);
            if (next < limit) {
                return base + next;
            }
            begin = base + limit;
        }
        return end;
    }

    // Return the next offloaded run and advance end beyond it. Metadata
    // already guarantees that every offloaded block in the request is full.
    __aicore__ inline uint32_t NextOffloadedRun(uint64_t bitmapBase, uint32_t length, uint32_t &end)
    {
        const uint32_t limit = ((length - 1U) >> kvBlockShift) + 1U;
        const uint32_t start = FindMixedBlock(bitmapBase, end >> kvBlockShift, limit, true);
        const uint32_t stop = FindMixedBlock(bitmapBase, start, limit, false);
        end = LIMtpC8Common::Min(length, stop << kvBlockShift);
        return LIMtpC8Common::Min(length, start << kvBlockShift);
    }

    __aicore__ inline bool AppendFillSources(uint64_t missBase, uint32_t length, uint32_t cacheCount,
                                              uint32_t unionCount, uint64_t bitmapBase, bool mixed)
    {
        uint32_t unionCursor = 0U;
        uint32_t filled = unionCount;
        int32_t unionSource = unionCursor < unionCount
            ? missSourcesGm.GetValue(missBase + unionCursor)
            : INT32_MAX;
        for (uint32_t end = mixed ? 0U : offloadStart; end < length && filled < cacheCount;) {
            const uint32_t begin = mixed ? NextOffloadedRun(bitmapBase, length, end) : end;
            if (!mixed) {
                end = length;
            }
            for (uint32_t source = begin; source < end && filled < cacheCount; ++source) {
                if (unionSource == static_cast<int32_t>(source)) {
                    ++unionCursor;
                    unionSource = unionCursor < unionCount
                        ? missSourcesGm.GetValue(missBase + unionCursor) : INT32_MAX;
                    continue;
                }
                missSourcesGm.SetValue(missBase + filled, static_cast<int32_t>(source));
                ++filled;
            }
        }
        return filled == cacheCount;
    }

    // Generate one immutable invalid block and reuse it to clear the complete
    // physical pool row.  Keep resident mapping and transfer-list writes on
    // their proven scalar path so this change measures only pool clearing.
    __aicore__ inline void ClearFirstDecodePool(uint32_t row)
    {
        const uint64_t cacheBase =
            static_cast<uint64_t>(row) * sourceCapacity;
        LocalTensor<int32_t> output = unionSourceBuf.Get<int32_t>();
        LocalTensor<float> invalid = output.ReinterpretCast<float>();

        // IEEE -0.0F has the INT32_MIN bit pattern used by invalid slots.
        // Do not rebuild the block or wait between chunks: it is immutable
        // until all MTE3 copies have completed.
        Duplicate(invalid, -0.0F, FIRST_DECODE_CLEAR_CHUNK);
        Sync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        for (uint32_t source = 0U; source < sourceCapacity;
             source += FIRST_DECODE_CLEAR_CHUNK) {
            const uint32_t valid =
                sourceCapacity - source < FIRST_DECODE_CLEAR_CHUNK
                    ? sourceCapacity - source
                    : FIRST_DECODE_CLEAR_CHUNK;
            DataCopyPad(
                cacheSlotsGm[cacheBase + source], output,
                {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0});
        }
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void PublishFirstDecodeLists(
        uint32_t batch, uint32_t cacheCount,
        LocalTensor<int32_t> residentSources, bool sourcesAlreadyPublished, uint32_t slotBase = 0U)
    {
        const uint64_t missBase =
            static_cast<uint64_t>(batch) * MISS_CAPACITY;
        LocalTensor<int32_t> identityBase = unionSourceBuf.Get<int32_t>();
        LocalTensor<int32_t> destinations =
            identityBase[FIRST_DECODE_LIST_CHUNK];

        // residentSources is already laid out as sorted union sources followed
        // by sorted fillers.  Preserve the Q1-Q7 single-DMA fast path.  The
        // exact Q8 list occupies 65536 bytes, one byte beyond DataCopyPad's
        // uint16 block-length range, so publish only that boundary in chunks.
        if (!sourcesAlreadyPublished) {
            Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            if (cacheCount <= FIRST_DECODE_SINGLE_DMA_MAX) {
                DataCopyPad(
                    missSourcesGm[missBase], residentSources,
                    {1, static_cast<uint16_t>(
                            cacheCount * sizeof(int32_t)), 0, 0});
            } else {
                for (uint32_t source = 0U; source < cacheCount;
                     source += FIRST_DECODE_LIST_CHUNK) {
                    const uint32_t valid =
                        cacheCount - source < FIRST_DECODE_LIST_CHUNK
                            ? cacheCount - source
                            : FIRST_DECODE_LIST_CHUNK;
                    DataCopyPad(
                        missSourcesGm[missBase + source],
                        residentSources[source],
                        {1, static_cast<uint16_t>(
                                valid * sizeof(int32_t)), 0, 0});
                }
            }
        }

        // Destination slots are the identity range [0, C).  Build the
        // immutable 0..4095 base once, then use Adds for each chunk.  This is
        // the same 4096-element Arange form used by the proven -3 identity
        // fill; generating 8192+ elements in one Arange corrupts some -2
        // transfer lists on the target platform.
        Arange<int32_t>(identityBase, static_cast<int32_t>(slotBase), 1,
                        static_cast<int32_t>(FIRST_DECODE_LIST_CHUNK));
        PipeBarrier<PIPE_V>();
        for (uint32_t slot = 0U; slot < cacheCount;
             slot += FIRST_DECODE_LIST_CHUNK) {
            const uint32_t valid =
                cacheCount - slot < FIRST_DECODE_LIST_CHUNK
                    ? cacheCount - slot
                    : FIRST_DECODE_LIST_CHUNK;
            LocalTensor<int32_t> values = identityBase;
            if (slot != 0U) {
                Adds(destinations, identityBase, static_cast<int32_t>(slot),
                     valid);
                PipeBarrier<PIPE_V>();
                values = destinations;
            }
            Sync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            DataCopyPad(
                missDestinationsGm[missBase + slot], values,
                {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0});
            Sync<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        }
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void ResolveFirstDecodeTopk(
        uint32_t queryStart, uint32_t queryEnd, uint32_t unionCount,
        LocalTensor<int32_t> unionSources, uint32_t cacheRow,
        bool resolveFromPool)
    {
        LocalTensor<int32_t> routeStorage = unionSourceBuf.Get<int32_t>();
        LocalTensor<int32_t> routeSources = routeStorage;
        LocalTensor<int32_t> routeDestinations = routeStorage[TOPK];
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            const auto split = static_cast<uint32_t>(routeMissCountsGm.GetValue(
                static_cast<uint64_t>(route) * ROUTE_COUNT_STRIDE));
            if (split == 0U) {
                continue;
            }
            const uint64_t topkBase = static_cast<uint64_t>(route) * TOPK;
            const uint32_t bytes = split * sizeof(int32_t);
            DataCopyPad(
                routeSources, topkSourcesGm[topkBase],
                AscendC::DataCopyExtParams{1, bytes, 0, 0, 0},
                AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);

            const uint64_t cacheBase = static_cast<uint64_t>(cacheRow) * sourceCapacity;
            uint32_t unionCursor = 0U;
            for (uint32_t position = 0U; position < split; ++position) {
                const int32_t source = routeSources.GetValue(position);
                if (resolveFromPool) {
                    routeDestinations.SetValue(position, cacheSlotsGm.GetValue(cacheBase + source));
                } else {
                    while (unionCursor < unionCount &&
                           unionSources.GetValue(unionCursor) < source) {
                        ++unionCursor;
                    }
                    routeDestinations.SetValue(position, static_cast<int32_t>(unionCursor));
                }
            }
            Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(
                topkDestinationsGm[topkBase], routeDestinations,
                {1, static_cast<uint16_t>(bytes), 0, 0});
            Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
    }

    __aicore__ inline void InitializeFirstDecode(uint32_t batch)
    {
        const uint32_t queryStart = batch == 0U ? 0U :
            static_cast<uint32_t>(actualSeqLengthsQueryGm.GetValue(batch - 1U));
        const uint32_t queryEnd =
            static_cast<uint32_t>(actualSeqLengthsQueryGm.GetValue(batch));
        if (queryStart >= queryEnd || queryEnd > tSize ||
            queryEnd - queryStart > MAX_ROUTES) {
            PublishCounts(batch, queryStart, queryEnd, 0, 0);
            return;
        }
        int32_t row = -1;
        uint32_t offloadEnd = 0U;
        uint32_t cacheCount = 0U;
        if (!ValidateOffloadRequest(batch, queryStart, queryEnd, row, offloadEnd,
                                    cacheCount)) {
            PublishSafeFailure(batch, queryStart, queryEnd);
            return;
        }
        const uint64_t cacheBase =
            static_cast<uint64_t>(row) * sourceCapacity;
        LocalTensor<int32_t> residentSources =
            pairInBuf.Get<float>().ReinterpretCast<int32_t>();
        LocalTensor<int32_t> unionSources =
            pairOutBuf.Get<float>().ReinterpretCast<int32_t>();
        uint32_t unionCount = 0U;
        const uint32_t routeCount = queryEnd - queryStart;
        const bool useLocalSelection =
            (routeCount <= LOCAL_MAX_ROUTES &&
             cacheCount <= FIRST_DECODE_SINGLE_DMA_MAX) ||
            (routeCount == LOCAL_FIRST_DECODE_ROUTES &&
             cacheCount <= LOCAL_FIRST_DECODE_MAX);
        const uint64_t missBase =
            static_cast<uint64_t>(batch) * MISS_CAPACITY;
        if (useLocalSelection) {
            if (!BuildFirstDecodeSelection(queryStart, queryEnd, offloadEnd,
                                           cacheCount, residentSources,
                                           unionSources, unionCount)) {
                PublishSafeFailure(batch, queryStart, queryEnd);
                return;
            }
        } else if (routeCount > LOCAL_FIRST_DECODE_ROUTES) {
            if (!BuildWideMissUnion(
                    batch, queryStart, queryEnd, offloadEnd, cacheCount,
                    residentSources, unionSources, unionCount) ||
                !AppendFillSources(missBase, offloadEnd, cacheCount, unionCount, 0U, false)) {
                PublishSafeFailure(batch, queryStart, queryEnd);
                return;
            }
        } else {
            uint64_t cursors[MAX_ROUTES] = {0U};
            uint64_t ends[MAX_ROUTES] = {0U};
            for (uint32_t route = 0U; route < routeCount; ++route) {
                const int32_t splitValue = routeMissCountsGm.GetValue(
                    static_cast<uint64_t>(queryStart + route) *
                    ROUTE_COUNT_STRIDE);
                if (splitValue < 0 ||
                    splitValue > static_cast<int32_t>(TOPK)) {
                    PublishSafeFailure(batch, queryStart, queryEnd);
                    return;
                }
                const uint64_t routeBase =
                    static_cast<uint64_t>(queryStart + route) * TOPK;
                const uint32_t split = static_cast<uint32_t>(splitValue);
                cursors[route] = routeBase;
                ends[route] = routeBase + split;
            }
            while (true) {
                int32_t nextSource = INT32_MAX;
                for (uint32_t segment = 0U; segment < routeCount; ++segment) {
                    if (cursors[segment] >= ends[segment]) continue;
                    const int32_t source =
                        topkSourcesGm.GetValue(cursors[segment]);
                    if (source < 0 ||
                        static_cast<uint32_t>(source) < offloadStart ||
                        static_cast<uint32_t>(source) >= offloadEnd) {
                        PublishSafeFailure(batch, queryStart, queryEnd);
                        return;
                    }
                    if (source < nextSource) nextSource = source;
                }
                if (nextSource == INT32_MAX) break;
                if (unionCount >= cacheCount ||
                    unionCount >= MISS_CAPACITY) {
                    PublishSafeFailure(batch, queryStart, queryEnd);
                    return;
                }
                missSourcesGm.SetValue(missBase + unionCount, nextSource);
                ++unionCount;
                for (uint32_t segment = 0U; segment < routeCount; ++segment) {
                    while (cursors[segment] < ends[segment] &&
                           topkSourcesGm.GetValue(cursors[segment]) ==
                               nextSource) {
                        ++cursors[segment];
                    }
                }
            }
            uint32_t unionCursor = 0U;
            uint32_t residentCount = unionCount;
            for (uint32_t source = offloadStart;
                 source < offloadEnd && residentCount < cacheCount; ++source) {
                if (unionCursor < unionCount &&
                    missSourcesGm.GetValue(missBase + unionCursor) ==
                        static_cast<int32_t>(source)) {
                    ++unionCursor;
                    continue;
                }
                missSourcesGm.SetValue(
                    missBase + residentCount, static_cast<int32_t>(source));
                ++residentCount;
            }
            if (residentCount != cacheCount) {
                PublishSafeFailure(batch, queryStart, queryEnd);
                return;
            }
        }
        ClearFirstDecodePool(static_cast<uint32_t>(row));
        for (uint32_t written = 0U; written < cacheCount; ++written) {
            const uint32_t source = static_cast<uint32_t>(
                useLocalSelection
                    ? residentSources.GetValue(written)
                    : missSourcesGm.GetValue(missBase + written));
            cacheSlotsGm.SetValue(cacheBase + source,
                                  static_cast<int32_t>(written));
        }
        PublishFirstDecodeLists(batch, cacheCount, residentSources,
                                !useLocalSelection);
        ResolveFirstDecodeTopk(queryStart, queryEnd, unionCount,
                               unionSources, static_cast<uint32_t>(row),
                               !useLocalSelection);
        PublishCounts(batch, queryStart, queryEnd,
                      static_cast<int32_t>(cacheCount),
                      ROUTE_COUNTS_FROM_WORKSPACE);
    }

    __aicore__ inline bool ValidateOffloadRequest(
        uint32_t batch, uint32_t queryStart, uint32_t queryEnd,
        int32_t &row, uint32_t &offloadEnd, uint32_t &cacheCount)
    {
        if (queryEnd <= queryStart || queryEnd > tSize ||
            (batch + 1U == batchSize && queryEnd != tSize) ||
            queryEnd - queryStart > MAX_ROUTES) return false;
        row = reqEntriesGm.GetValue(batch);
        const int32_t lengthValue = candidateLengthsGm.GetValue(batch);
        const int32_t cacheValue = cacheTokensGm.GetValue(batch);
        const int32_t actualValue = actualSeqLengthsKeyGm.GetValue(batch);
        const uint32_t routes = queryEnd - queryStart;
        const uint32_t alignmentMask = (1U << kvBlockShift) - 1U;
        const uint64_t end = uint64_t(offloadStart) + static_cast<uint32_t>(lengthValue);
        if (row < 0 || static_cast<uint32_t>(row) >= poolSize ||
            lengthValue < static_cast<int32_t>(TOPK) ||
            static_cast<uint32_t>(lengthValue) > sourceCapacity ||
            cacheValue < static_cast<int32_t>(TOPK) || cacheValue > lengthValue ||
            actualValue < static_cast<int32_t>(routes) ||
            actualValue > static_cast<int32_t>(sourceCapacity) ||
            end > static_cast<uint32_t>(actualValue) - routes + 1U ||
            ((offloadStart | static_cast<uint32_t>(lengthValue) |
              static_cast<uint32_t>(cacheValue)) & alignmentMask) != 0U) return false;
        if ((static_cast<uint32_t>(lengthValue) <= routes * TOPK && cacheValue != lengthValue) ||
            (static_cast<uint32_t>(lengthValue) > routes * TOPK &&
             (static_cast<uint32_t>(cacheValue) < routes * TOPK ||
              cacheValue > static_cast<int32_t>(MAX_CACHE_TOKENS)))) return false;
        offloadEnd = static_cast<uint32_t>(end);
        cacheCount = static_cast<uint32_t>(cacheValue);
        return true;
    }

    __aicore__ inline void PublishSafeFailure(uint32_t batch,
                                              uint32_t queryStart,
                                              uint32_t queryEnd)
    {
        const uint32_t safeStart = queryStart < tSize ? queryStart : tSize;
        const uint32_t safeEnd = queryEnd < tSize ? queryEnd : tSize;
        if (safeStart < safeEnd) {
            auto invalid = pairInBuf.Get<float>().ReinterpretCast<int32_t>();
            Duplicate(invalid, -1, TOPK);
            Sync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            for (uint32_t route = safeStart; route < safeEnd; ++route) {
                const uint64_t base = static_cast<uint64_t>(route) * TOPK;
                LIMtpC8ServiceVec::CopyOut(topkSourcesGm[base], invalid, TOPK);
                LIMtpC8ServiceVec::CopyOut(topkDestinationsGm[base], invalid, TOPK);
            }
            Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        PublishCounts(batch, safeStart, safeEnd, 0, 0);
    }

    enum class WideMissUnionResult { Ready, Invalid, Overflow };

    __aicore__ inline void PublishMissSourceChunk(uint64_t offset, LocalTensor<int32_t> sources, uint32_t count)
    {
        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(missSourcesGm[offset], sources,
                    {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0});
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    // Route prefixes are already sorted by source ID. Use the same merge for
    // large UB inputs and the GM fallback of both steady paths.
    template <bool local>
    __aicore__ inline bool MergeWideMissPrefixes(
        uint32_t queryStart, uint32_t routes, const uint32_t *lengths, const uint32_t *routeOffsets,
        uint64_t missBase, uint32_t capacity, LocalTensor<int32_t> unionSources, uint32_t &unionCount)
    {
        constexpr uint32_t gmChunk = TOPK;
        auto sources = pairInBuf.Get<float>().ReinterpretCast<int32_t>();
        uint32_t cursors[MAX_ROUTES] = {};
        uint64_t bases[MAX_ROUTES];
        for (uint32_t route = 0U; route < routes; ++route) {
            bases[route] = local ? routeOffsets[route] : uint64_t(queryStart + route) * TOPK;
        }
        unionCount = 0U;
        while (true) {
            int32_t nextSource = INT32_MAX;
            for (uint32_t route = 0U; route < routes; ++route) {
                if (cursors[route] == lengths[route]) {
                    continue;
                }
                const uint64_t index = bases[route] + cursors[route];
                const int32_t source = local ? sources.GetValue(index) : topkSourcesGm.GetValue(index);
                if (source < nextSource) {
                    nextSource = source;
                }
            }
            if (nextSource == INT32_MAX) {
                if (!local && unionCount % gmChunk != 0U) {
                    const uint32_t tail = unionCount % gmChunk;
                    PublishMissSourceChunk(missBase + unionCount - tail, unionSources, tail);
                }
                return true;
            }
            if (unionCount == capacity) {
                return false;
            }
            if (local) {
                unionSources.SetValue(unionCount, nextSource);
            } else {
                // Mixed validation and commit read this list through MTE2.
                // Publish through MTE3 instead of mixing cached scalar GM
                // stores with those DMA reads.
                const uint32_t lane = unionCount % gmChunk;
                unionSources.SetValue(lane, nextSource);
                if (lane + 1U == gmChunk) {
                    PublishMissSourceChunk(missBase + unionCount - lane, unionSources, gmChunk);
                }
            }
            ++unionCount;
            for (uint32_t route = 0U; route < routes; ++route) {
                while (cursors[route] < lengths[route]) {
                    const uint64_t index = bases[route] + cursors[route];
                    const int32_t source = local ? sources.GetValue(index) : topkSourcesGm.GetValue(index);
                    if (source != nextSource) {
                        break;
                    }
                    ++cursors[route];
                }
            }
        }
    }

    __aicore__ inline WideMissUnionResult BuildLocalWideMissUnion(
        uint32_t queryStart, uint32_t routeCount, const uint32_t *lengths, uint32_t total,
        uint32_t sourceMask, int32_t sourceBegin, uint32_t sourceEnd, bool captureOccurrences,
        uint32_t &unionCount)
    {
        uint32_t routeOffsets[MAX_ROUTES] = {};
        uint32_t routeStorageCount = 0U;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            routeOffsets[route] = routeStorageCount;
            routeStorageCount += (lengths[route] + GENERAL_ROUTE_ALIGN - 1U) /
                GENERAL_ROUTE_ALIGN * GENERAL_ROUTE_ALIGN;
        }
        if (routeStorageCount > 2U * CAPACITY) {
            return WideMissUnionResult::Overflow;
        }
        auto input = pairInBuf.Get<float>();
        auto workspace = pairOutBuf.Get<float>();
        auto routeSources = input.ReinterpretCast<int32_t>();
        auto unionSources = unionSourceBuf.Get<int32_t>();
        auto occurrences = occurrenceBuf.Get<uint32_t>();
        for (uint32_t route = 0U; route < routeCount; ++route) {
            if (lengths[route] != 0U) {
                DataCopyPad(routeSources[routeOffsets[route]], topkSourcesGm[uint64_t(queryStart + route) * TOPK],
                            {1, static_cast<uint32_t>(lengths[route] * sizeof(int32_t)), 0, 0, 0},
                            {false, 0, 0, 0});
            }
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        if (total > GENERAL_SORT_CAPACITY) {
            const bool fits = MergeWideMissPrefixes<true>(queryStart, routeCount, lengths, routeOffsets, 0U,
                                                         CAPACITY, unionSources, unionCount);
            return fits ? WideMissUnionResult::Ready : WideMissUnionResult::Overflow;
        }
        const uint32_t sortLength = MissSortLength(total);

        // SortAll consumes [keys, payloads] and emits interleaved
        // (key, payload) pairs.  Encode the same descending source
        // key used by the mature LI producer, while carrying the
        // four-bit route and final miss-prefix position as payload.
        LocalTensor<uint32_t> sortWords =
            workspace.ReinterpretCast<uint32_t>();
        // Vector instructions require 32-byte-aligned local starts.
        // routeOffsets already provide that alignment.  Retain their
        // small zero-filled gaps when they fit in the SortAll bucket;
        // the valid source keys sort ahead of every zero gap, so the
        // first `total` output pairs keep the original semantics.
        const bool useAlignedVectorBuild =
            routeStorageCount <= sortLength;
        if (useAlignedVectorBuild) {
            // Each miss prefix is source-ID sorted by the fused LI
            // producer.  Endpoint validation therefore proves every
            // source in the internal row is inside [sourceBegin, sourceEnd).
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                const uint32_t offset = routeOffsets[route];
                const int32_t first = routeSources.GetValue(offset);
                const int32_t last = routeSources.GetValue(
                    offset + lengths[route] - 1U);
                if (first < sourceBegin || last < first ||
                    static_cast<uint32_t>(last) >= sourceEnd) {
                    return WideMissUnionResult::Invalid;
                }
            }

            LocalTensor<int32_t> sortInts =
                workspace.ReinterpretCast<int32_t>();
            // The route prefixes arrived through MTE2.  The scalar
            // endpoint checks above are covered by MTE2_S, while the
            // following vector key construction needs its own direct
            // MTE2_V dependency before reading the same UB rows.
            Sync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            Duplicate(sortInts, 0, sortLength);
            Duplicate(sortInts[sortLength], 0, sortLength);
            PipeBarrier<PIPE_V>();
            // Generate the common 0..2047 route-position row once.
            // Reissuing variable-length ArithProgression operations
            // for adjacent payload ranges leaves a target-dependent
            // V-pipe hazard (observed on the FP16 Q5/2049 boundary).
            // pairInBuf's upper half is outside SortAll's temporary
            // range and is later reused by deduplication, so it is a
            // safe transient home for this fixed position row.
            LocalTensor<int32_t> positionBase =
                input[CAPACITY].ReinterpretCast<int32_t>();
            ArithProgression<int32_t>(positionBase, 0, 1, TOPK);
            PipeBarrier<PIPE_V>();
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                const uint32_t offset = routeOffsets[route];
                Muls(sortInts[offset], routeSources[offset], -1,
                     lengths[route]);
            }
            PipeBarrier<PIPE_V>();
            const int32_t keyBase = static_cast<int32_t>(
                MISS_KEY_BASE_BITS + sourceMask);
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                const uint32_t offset = routeOffsets[route];
                Adds(sortInts[offset], sortInts[offset], keyBase,
                     lengths[route]);
                Adds(sortInts[sortLength + offset], positionBase,
                     static_cast<int32_t>(
                         route << ROUTE_POSITION_BITS),
                     lengths[route]);
            }
            PipeBarrier<PIPE_V>();
        } else {
            // A padded route layout can cross a SortAll capacity
            // boundary even though the compact occurrence count does
            // not.  Keep the existing scalar compaction there rather
            // than doubling the sorting work for a few alignment
            // gaps (for example, 4095 occurrences across six routes).
            uint32_t packed = 0U;
            for (uint32_t route = 0U; route < routeCount; ++route) {
                for (uint32_t position = 0U;
                     position < lengths[route]; ++position) {
                    const int32_t source = routeSources.GetValue(
                        routeOffsets[route] + position);
                    if (source < sourceBegin ||
                        static_cast<uint32_t>(source) >= sourceEnd) {
                        return WideMissUnionResult::Invalid;
                    }
                    sortWords.SetValue(
                        packed,
                        MISS_KEY_BASE_BITS + sourceMask -
                            static_cast<uint32_t>(source));
                    sortWords.SetValue(
                        sortLength + packed,
                        (route << ROUTE_POSITION_BITS) | position);
                    ++packed;
                }
            }
            for (uint32_t index = total; index < sortLength; ++index) {
                sortWords.SetValue(index, 0U);
                sortWords.SetValue(sortLength + index, 0U);
            }
            Sync<HardEvent::S_V>(HardEvent::S_V);
        }
        LIMtpC8ServiceVec::SortAll(workspace, input, sortLength);
        PipeBarrier<PIPE_V>();

        unionCount = DeduplicateMergedMisses(
            workspace, input, total, unionSources, occurrences,
            captureOccurrences, sourceMask);
        return WideMissUnionResult::Ready;
    }

    __aicore__ inline void ProcessGenericSteady(uint32_t batch,
                                                uint32_t queryStart,
                                                uint32_t queryEnd)
    {
        int32_t row = -1;
        uint32_t offloadEnd = 0U;
        uint32_t cacheCount = 0U;
        if (!ValidateOffloadRequest(batch, queryStart, queryEnd,
                                    row, offloadEnd, cacheCount)) {
            PublishSafeFailure(batch, queryStart, queryEnd);
            return;
        }
        const uint64_t cacheBase = static_cast<uint64_t>(row) * sourceCapacity;
        const uint64_t missBase =
            static_cast<uint64_t>(batch) * MISS_CAPACITY;
        // Identity-to-offload normalization is handled once by
        // PrepareNonOffloadRows.  Steady decode must not rescan the row.
        uint32_t missCount = 0U;
        const bool singleRoute = queryEnd - queryStart == 1U;
        if (singleRoute) {
            const uint64_t topkBase = static_cast<uint64_t>(queryStart) * TOPK;
            const int32_t routeMissValue = routeMissCountsGm.GetValue(
                static_cast<uint64_t>(queryStart) * ROUTE_COUNT_STRIDE);
            const uint32_t routeMiss = routeMissValue >= 0 && routeMissValue <= static_cast<int32_t>(TOPK)
                ? static_cast<uint32_t>(routeMissValue) : 0U;
            for (uint32_t position = 0U; position < routeMiss; ++position) {
                const int32_t source = topkSourcesGm.GetValue(topkBase + position);
                if (source >= 0 && static_cast<uint32_t>(source) >= offloadStart &&
                    static_cast<uint32_t>(source) < offloadEnd &&
                    cacheSlotsGm.GetValue(cacheBase + static_cast<uint32_t>(source)) < 0) {
                    missSourcesGm.SetValue(missBase + missCount, source);
                    ++missCount;
                }
            }
        } else {
            uint32_t routeMisses[MAX_ROUTES] = {0U};
            const uint32_t routes = queryEnd - queryStart;
            for (uint32_t route = 0U; route < routes; ++route) {
                const int32_t value = routeMissCountsGm.GetValue(
                    static_cast<uint64_t>(queryStart + route) *
                    ROUTE_COUNT_STRIDE);
                routeMisses[route] = value >= 0 &&
                        value <= static_cast<int32_t>(TOPK)
                    ? static_cast<uint32_t>(value) : 0U;
            }
            if (!MergeWideMissPrefixes<false>(queryStart, routes, routeMisses, nullptr, missBase, MISS_CAPACITY,
                                              unionSourceBuf.Get<int32_t>(), missCount)) {
                PublishSafeFailure(batch, queryStart, queryEnd);
                return;
            }
        }
        uint32_t victim = 0U;
        uint32_t missPosition = 0U;
        const int32_t singleMissValue = routeMissCountsGm.GetValue(
            static_cast<uint64_t>(queryStart) * ROUTE_COUNT_STRIDE);
        const uint32_t singleMissCount = singleMissValue >= 0 && singleMissValue <= static_cast<int32_t>(TOPK)
            ? static_cast<uint32_t>(singleMissValue) : 0U;
        uint32_t hitPosition = singleMissCount;
        const uint64_t singleTopkBase = static_cast<uint64_t>(queryStart) * TOPK;
        for (uint32_t source = offloadStart; source < offloadEnd && victim < missCount; ++source) {
            const int32_t slot = cacheSlotsGm.GetValue(cacheBase + source);
            bool selected = false;
            if (singleRoute) {
                while (missPosition < singleMissCount &&
                       topkSourcesGm.GetValue(singleTopkBase + missPosition) <
                           static_cast<int32_t>(source)) ++missPosition;
                while (hitPosition < TOPK &&
                       topkSourcesGm.GetValue(singleTopkBase + hitPosition) <
                           static_cast<int32_t>(source)) ++hitPosition;
                selected = (missPosition < singleMissCount &&
                    topkSourcesGm.GetValue(singleTopkBase + missPosition) == static_cast<int32_t>(source)) ||
                    (hitPosition < TOPK &&
                     topkSourcesGm.GetValue(singleTopkBase + hitPosition) == static_cast<int32_t>(source));
            } else {
                selected = TopkContains(queryStart, queryEnd,
                                        static_cast<int32_t>(source));
            }
            if (slot < 0 || selected) continue;
            const int32_t incoming = missSourcesGm.GetValue(missBase + victim);
            cacheSlotsGm.SetValue(cacheBase + source, INVALID_CACHE_SLOT);
            cacheSlotsGm.SetValue(cacheBase + static_cast<uint32_t>(incoming), slot);
            missDestinationsGm.SetValue(missBase + victim, slot);
            ++victim;
        }
        if (victim != missCount) {
            PublishSafeFailure(batch, queryStart, queryEnd);
            return;
        }
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            const uint64_t base = static_cast<uint64_t>(route) * TOPK;
            const uint32_t count = static_cast<uint32_t>(routeMissCountsGm.GetValue(
                uint64_t(route) * ROUTE_COUNT_STRIDE));
            for (uint32_t position = 0U; position < count; ++position) {
                const int32_t source = topkSourcesGm.GetValue(base + position);
                const int32_t slot = source >= 0 && static_cast<uint32_t>(source) < offloadEnd
                    ? cacheSlotsGm.GetValue(cacheBase + static_cast<uint32_t>(source)) : -1;
                topkDestinationsGm.SetValue(base + position, slot);
            }
        }
        PublishCounts(batch, queryStart, queryEnd,
                      static_cast<int32_t>(missCount),
                      ROUTE_COUNTS_FROM_WORKSPACE);
    }

    __aicore__ inline void MergeMissPairs(uint32_t batch, const uint32_t *lengths,
                                          LocalTensor<float> input, LocalTensor<float> output)
    {
        const uint64_t pairBase = static_cast<uint64_t>(batch) * CAPACITY;
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            if (lengths[route] == 0U) {
                continue;
            }
            const uint64_t gmOffset =
                pairBase + (route % 2U) * PAIR_WORDS;
            const AscendC::DataCopyExtParams copy{
                1, static_cast<uint32_t>(lengths[route] * 2U * sizeof(float)),
                0, 0, 0};
            const AscendC::DataCopyPadExtParams<float> pad{
                false, 0, 0, 0.0F};
            if (route < 2U) {
                DataCopyPad(input[route * PAIR_WORDS], pair0Gm[gmOffset],
                            copy, pad);
            } else {
                DataCopyPad(input[route * PAIR_WORDS], pair1Gm[gmOffset],
                            copy, pad);
            }
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);

        Sync<HardEvent::S_V>(HardEvent::S_V);
        MrgSort4Info params;
        params.elementLengths[0] = lengths[0];
        params.elementLengths[1] = lengths[1];
        params.elementLengths[2] = lengths[2];
        params.elementLengths[3] = lengths[3];
        params.ifExhaustedSuspension = false;
        params.validBit = (lengths[0] > 0U ? 0b0001 : 0U) |
                          (lengths[1] > 0U ? 0b0010 : 0U) |
                          (lengths[2] > 0U ? 0b0100 : 0U) |
                          (lengths[3] > 0U ? 0b1000 : 0U);
        params.repeatTimes = 1;
        MrgSortSrcList<float> sources;
        sources.src1 = input;
        sources.src2 = input[PAIR_WORDS];
        sources.src3 = input[PAIR_WORDS * 2U];
        sources.src4 = input[PAIR_WORDS * 3U];
        MrgSort<float>(output, sources, params);
        PipeBarrier<PIPE_V>();
    }

    // Q=1..14 steady path. Q=1..4 reuse the mature MrgSort4/vector-dedup path.
    // Q=5..14 concatenate up to 4096 miss occurrences and reuse the proven
    // fixed-size SortAll pipeline; larger correctness boundaries retain the
    // source-sorted k-way union. Both paths carry occurrence metadata so slot
    // Q1-Q7 also carry occurrence metadata; wider routes stream their
    // destination publication through one reusable local row.
    __aicore__ inline void ProcessGeneralizedSteady(uint32_t batch,
                                                    uint32_t queryStart,
                                                    uint32_t queryEnd)
    {
        int32_t row = -1;
        uint32_t offloadEnd = 0U;
        uint32_t cacheCount = 0U;
        if (!ValidateOffloadRequest(batch, queryStart, queryEnd, row, offloadEnd,
                                    cacheCount)) {
            PublishSafeFailure(batch, queryStart, queryEnd);
            return;
        }
        const uint32_t sourceMask = SourceMaskForLength(actualSeqLengthsKeyGm.GetValue(batch));
        const uint32_t routeCount = queryEnd - queryStart;
        LocalTensor<float> input = pairInBuf.Get<float>();
        LocalTensor<float> workspace = pairOutBuf.Get<float>();
        LocalTensor<int32_t> routeSources =
            input.ReinterpretCast<int32_t>();
        LocalTensor<int32_t> unionSources = unionSourceBuf.Get<int32_t>();
        LocalTensor<int32_t> unionDestinations =
            workspace.ReinterpretCast<int32_t>()[CAPACITY];
        LocalTensor<float> accumulator = workspace;
        LocalTensor<int32_t> countLocal =
            occurrenceBuf.Get<uint32_t>().ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> occurrences = occurrenceBuf.Get<uint32_t>();
        const bool useMaturePairUnion = routeCount <= ROUTES;

        uint32_t lengths[MAX_ROUTES] = {0U};
        uint32_t total = 0U;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const int32_t value = routeMissCountsGm.GetValue(uint64_t(queryStart + route) * ROUTE_COUNT_STRIDE);
            lengths[route] = value > 0 && value <= static_cast<int32_t>(TOPK) ? static_cast<uint32_t>(value) : 0U;
            total += lengths[route];
        }
        if (total == 0U) {
            PublishCounts(batch, queryStart, queryEnd, 0, 0);
            return;
        }

        uint32_t unionCount = 0U;
        const bool capturedOccurrences = routeCount <= LOCAL_MAX_ROUTES && UseCompactOccurrenceMap(total);
        if (useMaturePairUnion) {
            MergeMissPairs(batch, lengths, input, workspace);
            unionCount = DeduplicateMergedMisses(
                workspace, input, total, unionSources, occurrences, capturedOccurrences, sourceMask);
        } else {
            const auto result = BuildLocalWideMissUnion(queryStart, routeCount, lengths, total, sourceMask,
                                                        static_cast<int32_t>(offloadStart), offloadEnd,
                                                        capturedOccurrences, unionCount);
            if (result == WideMissUnionResult::Invalid) {
                PublishSafeFailure(batch, queryStart, queryEnd);
                return;
            }
            if (result == WideMissUnionResult::Overflow) {
                ProcessGenericSteady(batch, queryStart, queryEnd);
                return;
            }
        }

        const uint32_t updated = FindGeneralEvictSlotsAndUpdateCache(
            queryStart, routeCount, offloadEnd, cacheCount,
            static_cast<uint32_t>(row), unionCount, lengths, input,
            accumulator, unionSources, unionDestinations, sourceMask == LONG_SOURCE_MASK);

        LocalTensor<int32_t> topkDestinationRows = routeSources;
        bool topkDestinationsPublished = false;
        if (capturedOccurrences) {
            // unionDestinations occupies workspace's upper half.  Q5-Q7
            // destination rows extend past route 3 and would overwrite that
            // union-slot list before it is published to missDestinationsGm.
            // Eviction has finished using input at this point, and pairInBuf
            // is statically large enough for all seven TopK rows, so publish
            // the occurrence expansion there instead.
            PrepareTopkRows(total, updated, occurrences, unionDestinations,
                            input);
            topkDestinationRows = input.ReinterpretCast<int32_t>();
        } else {
            // Stream each miss prefix through one reusable row so Q8-Q14
            // never require all destination rows to coexist in local UB.
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) {
                    continue;
                }
                DataCopyPad(
                    routeSources,
                    topkSourcesGm[
                        static_cast<uint64_t>(queryStart + route) * TOPK],
                    AscendC::DataCopyExtParams{
                        1,
                        static_cast<uint32_t>(lengths[route] *
                                              sizeof(int32_t)),
                        0, 0, 0},
                    AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                uint32_t unionCursor = 0U;
                for (uint32_t position = 0U;
                     position < lengths[route]; ++position) {
                    const int32_t source = routeSources.GetValue(position);
                    while (unionCursor < updated &&
                           unionSources.GetValue(unionCursor) < source) {
                        ++unionCursor;
                    }
                    routeSources.SetValue(
                        position,
                        unionCursor < updated &&
                                unionSources.GetValue(unionCursor) == source
                            ? unionDestinations.GetValue(unionCursor)
                            : -1);
                }
                Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(
                    topkDestinationsGm[
                        static_cast<uint64_t>(queryStart + route) * TOPK],
                    routeSources,
                    {1, static_cast<uint16_t>(lengths[route] *
                                               sizeof(int32_t)),
                     0, 0});
                Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            }
            topkDestinationsPublished = true;
        }

        countLocal.SetValue(0U, static_cast<int32_t>(updated));
        for (uint32_t route = 0U; route < routeCount; ++route) {
            countLocal.SetValue(ROUTE_COUNT_STRIDE + route,
                                static_cast<int32_t>(lengths[route]));
        }
        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (updated != 0U) {
            const uint64_t missBase =
                static_cast<uint64_t>(batch) * MISS_CAPACITY;
            const uint16_t unionBytes =
                static_cast<uint16_t>(updated * sizeof(int32_t));
            DataCopyPad(missSourcesGm[missBase], unionSources,
                        {1, unionBytes, 0, 0});
            DataCopyPad(missDestinationsGm[missBase], unionDestinations,
                        {1, unionBytes, 0, 0});
            for (uint32_t route = 0U;
                 !topkDestinationsPublished && route < routeCount; ++route) {
                if (lengths[route] == 0U) {
                    continue;
                }
                DataCopyPad(
                    topkDestinationsGm[
                        static_cast<uint64_t>(queryStart + route) * TOPK],
                    topkDestinationRows[route * TOPK],
                    {1,
                     static_cast<uint16_t>(lengths[route] *
                                           sizeof(int32_t)),
                     0, 0});
            }
        }
        DataCopyPad(countsGm[batch], countLocal,
                    {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        DataCopyPad(
            topkMissCountsGm[queryStart], countLocal[ROUTE_COUNT_STRIDE],
            {1, static_cast<uint16_t>(routeCount * sizeof(int32_t)), 0, 0});
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline uint32_t HashEvictScanSeed(uint32_t actual, uint32_t cacheRow)
    {
        uint32_t value = actual ^ ((cacheRow + 1U) * 0x9e3779b9U);
        value ^= value >> 16U;
        value *= 0x7feb352dU;
        value ^= value >> 15U;
        value *= 0x846ca68bU;
        value ^= value >> 16U;
        return value;
    }

    __aicore__ inline void SortEvictChunk(LocalTensor<float> dst,
                                          LocalTensor<float> key,
                                          LocalTensor<uint32_t> payload,
                                          LocalTensor<float> tmp)
    {
        Sort32(tmp, key, payload, EVICT_SORT_REPEATS);
        PipeBarrier<PIPE_V>();
        MrgSort4Info params;
        params.elementLengths[0] = 32U;
        params.elementLengths[1] = 32U;
        params.elementLengths[2] = 32U;
        params.elementLengths[3] = 32U;
        params.ifExhaustedSuspension = false;
        params.validBit = 0b1111;
        params.repeatTimes = 1;
        for (uint32_t group = 0U; group < 4U; ++group) {
            const uint32_t offset = group * 256U;
            MrgSortSrcList<float> sources;
            sources.src1 = tmp[offset];
            sources.src2 = tmp[offset + 64U];
            sources.src3 = tmp[offset + 128U];
            sources.src4 = tmp[offset + 192U];
            MrgSort<float>(dst[offset], sources, params);
        }
        PipeBarrier<PIPE_V>();
        params.elementLengths[0] = 128U;
        params.elementLengths[1] = 128U;
        params.elementLengths[2] = 128U;
        params.elementLengths[3] = 128U;
        MrgSortSrcList<float> sources;
        sources.src1 = dst;
        sources.src2 = dst[256U];
        sources.src3 = dst[512U];
        sources.src4 = dst[768U];
        MrgSort<float>(tmp, sources, params);
        PipeBarrier<PIPE_V>();
        DataCopy(dst, tmp, EVICT_PAIR_WORDS);
        PipeBarrier<PIPE_V>();
    }

    // Build one 512-token victim block.  A valid key is the negated sum of
    // the four route scores, so a descending sort places the lowest aggregate
    // score first.  Tokens in any route TopK and uncached tokens are masked.
    __aicore__ inline void BuildEvictCandidateChunk(
        uint32_t queryStart, uint32_t cacheRow, uint32_t start, uint32_t valid,
        const float thresholds[ROUTES], LocalTensor<float> chunkPair,
        LocalTensor<float> scratch, bool longSource)
    {
        LocalTensor<float> score0 = scratch;
        LocalTensor<float> score1 = scratch[EVICT_CHUNK];
        LocalTensor<float> score2 = scratch[EVICT_CHUNK * 2U];
        LocalTensor<float> score3 = scratch[EVICT_CHUNK * 3U];
        LocalTensor<float> key = scratch[EVICT_CHUNK * 4U];
        LocalTensor<float> temp = scratch[EVICT_CHUNK * 5U];
        LocalTensor<int32_t> slots = scratch[EVICT_CHUNK * 6U].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> payload = scratch[EVICT_CHUNK * 7U].ReinterpretCast<uint32_t>();
        LocalTensor<uint8_t> invalidMask = scratch[EVICT_CHUNK * 8U].ReinterpretCast<uint8_t>();
        LocalTensor<float> invalidKey =
            scratch[EVICT_CHUNK * 8U + EVICT_MASK_WORK_FLOATS];
        LocalTensor<float> sortTmp = scratch[EVICT_CHUNK * 10U];

        const uint64_t requestRoute = queryStart;
        DataCopyPad(score0, scoreScratchGm[requestRoute * scoreStride + start],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{
                        true, 0, static_cast<uint8_t>((8U - valid % 8U) % 8U), 0.0F});
        DataCopyPad(score1, scoreScratchGm[(requestRoute + 1U) * scoreStride + start],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{
                        true, 0, static_cast<uint8_t>((8U - valid % 8U) % 8U), 0.0F});
        DataCopyPad(score2, scoreScratchGm[(requestRoute + 2U) * scoreStride + start],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{
                        true, 0, static_cast<uint8_t>((8U - valid % 8U) % 8U), 0.0F});
        DataCopyPad(score3, scoreScratchGm[(requestRoute + 3U) * scoreStride + start],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<float>{
                        true, 0, static_cast<uint8_t>((8U - valid % 8U) % 8U), 0.0F});
        DataCopyPad(slots,
                    cacheSlotsGm[static_cast<uint64_t>(cacheRow) * sourceCapacity + start],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(valid * sizeof(int32_t)), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        // Preserve the requested eviction ordering: lower aggregate score is
        // better, hence a descending sort over the negated four-route sum.
        Add(key, score0, score1, valid);
        PipeBarrier<PIPE_V>();
        Add(temp, score2, score3, valid);
        PipeBarrier<PIPE_V>();
        Add(key, key, temp, valid);
        PipeBarrier<PIPE_V>();
        Muls(key, key, -1.0F, valid);
        PipeBarrier<PIPE_V>();

        Duplicate(invalidKey, INVALID_EVICT_KEY, EVICT_CHUNK);
        PipeBarrier<PIPE_V>();

        // Do not use a signed vector comparison against INT32_MIN here.  On
        // the target this path must recognize both the standardized INT32_MIN
        // pool sentinel and the historical -1 sentinel.  Extracting the sign
        // bit produces exactly 0 or 1, so the following equality comparison
        // is scalar-safe and prevents cold sources from entering victim sort.
        LocalTensor<int32_t> slotSign = temp.ReinterpretCast<int32_t>();
        ShiftRight(slotSign.ReinterpretCast<uint32_t>(),
                   slots.ReinterpretCast<uint32_t>(), 31U, valid);
        PipeBarrier<PIPE_V>();
        CompareScalar(invalidMask, slotSign, 1, CMPMODE::EQ, valid);
        PipeBarrier<PIPE_V>();
        Select(key, invalidMask, invalidKey, key,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, valid);
        PipeBarrier<PIPE_V>();

        // Pack only after invalid cache entries have been excluded.  Their
        // payload bit pattern is irrelevant because their sort key is masked.
        // The payload is [slot:15 | source_low17].  Preserve the historical
        // direct source construction on the short path; long-source high
        // bits belong exclusively in TagLongEvictSource's sort-key tag.
        const uint32_t payloadStart = longSource
            ? (start & PACKED_SOURCE_MASK) : start;
        ArithProgression<int32_t>(
            payload.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(payloadStart), 1,
            EVICT_CHUNK);
        PipeBarrier<PIPE_V>();
        if (longSource) {
            // Keep the mature [slot:15 | source_low17] payload and carry
            // only the missing source high bits in the sort-key tag.
            TagLongEvictSource(key, start, valid);
        }
        ShiftLeft(slots.ReinterpretCast<uint32_t>(),
                  slots.ReinterpretCast<uint32_t>(),
                  PACKED_SOURCE_BITS, valid);
        PipeBarrier<PIPE_V>();
        Add(payload.ReinterpretCast<int32_t>(),
            payload.ReinterpretCast<int32_t>(), slots, valid);
        PipeBarrier<PIPE_V>();

        // Build one protection margin instead of repeatedly selecting into
        // key.  margin >= 0 means the token belongs to at least one route's
        // TopK (ties included) and therefore cannot be evicted.
        Adds(score0, score0, -ProtectionThresholdForChunk(thresholds[0], longSource, start), valid);
        PipeBarrier<PIPE_V>();
        Adds(score1, score1, -ProtectionThresholdForChunk(thresholds[1], longSource, start), valid);
        PipeBarrier<PIPE_V>();
        Max(score0, score0, score1, valid);
        PipeBarrier<PIPE_V>();
        Adds(score2, score2, -ProtectionThresholdForChunk(thresholds[2], longSource, start), valid);
        PipeBarrier<PIPE_V>();
        Max(score0, score0, score2, valid);
        PipeBarrier<PIPE_V>();
        Adds(score3, score3, -ProtectionThresholdForChunk(thresholds[3], longSource, start), valid);
        PipeBarrier<PIPE_V>();
        Max(score0, score0, score3, valid);
        PipeBarrier<PIPE_V>();

        // AscendC's proven protection path compares the negated margin with
        // zero using LE: margin >= 0 iff -margin <= 0.  This protects every
        // token selected by at least one of the four TopK routes, including
        // threshold ties.
        Muls(score0, score0, -1.0F, valid);
        PipeBarrier<PIPE_V>();
        CompareScalar(invalidMask, score0, 0.0F, CMPMODE::LE, valid);
        PipeBarrier<PIPE_V>();
        Select(key, invalidMask, invalidKey, key,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, valid);
        PipeBarrier<PIPE_V>();
        if (valid < EVICT_CHUNK) {
            Duplicate(key[valid], INVALID_EVICT_KEY, EVICT_CHUNK - valid);
            PipeBarrier<PIPE_V>();
        }
        SortEvictChunk(chunkPair, key, payload, sortTmp);
    }

    // Runtime-route extension of the mature four-route victim builder.  Keep
    // the same aggregate-score ordering, threshold protection, slot codec and
    // 512-token SortEvictChunk implementation; only the number and GM origin
    // of score rows are generalized.
    __aicore__ inline void BuildGeneralEvictCandidateChunk(
        uint32_t queryStart, uint32_t routeCount, uint32_t cacheRow,
        uint32_t start, uint32_t valid,
        const float thresholds[MAX_ROUTES], LocalTensor<float> chunkPair,
        LocalTensor<float> scratch, bool longSource)
    {
        LocalTensor<float> key = scratch[EVICT_CHUNK * MAX_ROUTES];
        LocalTensor<float> temp = scratch[EVICT_CHUNK * (MAX_ROUTES + 1U)];
        LocalTensor<int32_t> slots =
            scratch[EVICT_CHUNK * (MAX_ROUTES + 2U)].ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> payload =
            scratch[EVICT_CHUNK * (MAX_ROUTES + 3U)].ReinterpretCast<uint32_t>();
        LocalTensor<uint8_t> invalidMask =
            scratch[EVICT_CHUNK * (MAX_ROUTES + 4U)].ReinterpretCast<uint8_t>();
        LocalTensor<float> invalidKey =
            scratch[EVICT_CHUNK * (MAX_ROUTES + 4U) +
                    EVICT_MASK_WORK_FLOATS];
        LocalTensor<float> sortTmp =
            scratch[EVICT_CHUNK * (MAX_ROUTES + 6U)];

        for (uint32_t route = 0U; route < routeCount; ++route) {
            LocalTensor<float> score = scratch[route * EVICT_CHUNK];
            DataCopyPad(
                score,
                scoreScratchGm[
                    static_cast<uint64_t>(queryStart + route) * scoreStride +
                    start],
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(valid * sizeof(float)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{
                    true, 0,
                    static_cast<uint8_t>((8U - valid % 8U) % 8U), 0.0F});
        }
        DataCopyPad(
            slots,
            cacheSlotsGm[
                static_cast<uint64_t>(cacheRow) * sourceCapacity + start],
            AscendC::DataCopyExtParams{
                1, static_cast<uint32_t>(valid * sizeof(int32_t)), 0, 0, 0},
            AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        Adds(key, scratch, 0.0F, valid);
        PipeBarrier<PIPE_V>();
        for (uint32_t route = 1U; route < routeCount; ++route) {
            Add(key, key, scratch[route * EVICT_CHUNK], valid);
            PipeBarrier<PIPE_V>();
        }
        Muls(key, key, -1.0F, valid);
        PipeBarrier<PIPE_V>();
        Duplicate(invalidKey, INVALID_EVICT_KEY, EVICT_CHUNK);
        PipeBarrier<PIPE_V>();

        // See the mature four-route builder above.  A sign-bit extraction is
        // required because direct signed CompareScalar(slot, 0, LT) does not
        // reliably mask the standardized INT32_MIN sentinel on this target.
        LocalTensor<int32_t> slotSign = temp.ReinterpretCast<int32_t>();
        ShiftRight(slotSign.ReinterpretCast<uint32_t>(),
                   slots.ReinterpretCast<uint32_t>(), 31U, valid);
        PipeBarrier<PIPE_V>();
        CompareScalar(invalidMask, slotSign, 1, CMPMODE::EQ, valid);
        PipeBarrier<PIPE_V>();
        Select(key, invalidMask, invalidKey, key,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, valid);
        PipeBarrier<PIPE_V>();

        // Reuse scores[0] as the running max threshold margin.  A nonnegative
        // margin means that at least one route protects this source.
        Adds(scratch, scratch, -ProtectionThresholdForChunk(thresholds[0], longSource, start), valid);
        PipeBarrier<PIPE_V>();
        for (uint32_t route = 1U; route < routeCount; ++route) {
            Adds(temp, scratch[route * EVICT_CHUNK],
                 -ProtectionThresholdForChunk(thresholds[route], longSource, start), valid);
            PipeBarrier<PIPE_V>();
            Max(scratch, scratch, temp, valid);
            PipeBarrier<PIPE_V>();
        }

        // Preserve direct source construction on the short path.  Keep long
        // source high bits out of the packed slot field, matching Q=4.
        const uint32_t payloadStart = longSource
            ? (start & PACKED_SOURCE_MASK) : start;
        ArithProgression<int32_t>(
            payload.ReinterpretCast<int32_t>(),
            static_cast<int32_t>(payloadStart), 1,
            EVICT_CHUNK);
        PipeBarrier<PIPE_V>();
        if (longSource) {
            TagLongEvictSource(key, start, valid);
        }
        ShiftLeft(slots.ReinterpretCast<uint32_t>(),
                  slots.ReinterpretCast<uint32_t>(),
                  PACKED_SOURCE_BITS, valid);
        PipeBarrier<PIPE_V>();
        Add(payload.ReinterpretCast<int32_t>(),
            payload.ReinterpretCast<int32_t>(), slots, valid);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, -1.0F, valid);
        PipeBarrier<PIPE_V>();
        CompareScalar(invalidMask, scratch, 0.0F, CMPMODE::LE, valid);
        PipeBarrier<PIPE_V>();
        Select(key, invalidMask, invalidKey, key,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, valid);
        PipeBarrier<PIPE_V>();
        if (valid < EVICT_CHUNK) {
            Duplicate(key[valid], INVALID_EVICT_KEY, EVICT_CHUNK - valid);
            PipeBarrier<PIPE_V>();
        }
        SortEvictChunk(chunkPair, key, payload, sortTmp);
    }

    // This scalar prefix walk is reserved for correctness/fallback paths.  The
    // steady union-miss<=512 path checks its exact kth key in O(1) instead.
    __aicore__ inline uint32_t ValidCandidatePrefix(LocalTensor<float> pairs,
                                                    uint32_t capacity)
    {
        uint32_t count = 0U;
        while (count < capacity &&
               pairs.GetValue(count * 2U) > EVICT_STOP_KEY) {
            ++count;
        }
        return count;
    }

    __aicore__ inline uint32_t ScalarDeduplicateKeys(
        LocalTensor<uint32_t> keyBits, uint32_t total,
        LocalTensor<int32_t> unionSources, uint32_t sourceMask)
    {
        uint32_t count = 0U;
        int32_t last = -1;
        for (uint32_t index = 0U; index < total; ++index) {
            const uint32_t key = keyBits.GetValue(index);
            const int32_t sourceId = static_cast<int32_t>(
                sourceMask - (key - MISS_KEY_BASE_BITS));
            if (sourceId != last) {
                unionSources.SetValue(count++, sourceId);
                last = sourceId;
            }
        }
        return count;
    }

    // MrgSort leaves the four miss prefixes as one source-key-sorted pair
    // list.  Extract the keys, compare each key with its predecessor, and
    // compact only first occurrences.  This replaces the typical 4*N scalar
    // walk with vector Gather/Compare/GatherMask operations.  The input and
    // merged tensors are scratch after the key extraction, so this path adds
    // neither UB nor GM workspace.
    __aicore__ inline uint32_t DeduplicateMergedMisses(
        LocalTensor<float> merged, LocalTensor<float> scratch,
        uint32_t total, LocalTensor<int32_t> unionSources,
        LocalTensor<uint32_t> occurrences, bool captureOccurrences,
        uint32_t sourceMask)
    {
        // The LI producer stores (route, final miss-prefix position) in the
        // pair payload.  Extract it before merged is reused for predecessor
        // keys and compare-mask work below.
        if (captureOccurrences) {
            LIMtpC8ServiceVec::ExtractIndex(
                occurrences, merged.ReinterpretCast<uint32_t>(), total);
        }
        LocalTensor<uint32_t> keyBits =
            scratch.ReinterpretCast<uint32_t>();
        LIMtpC8ServiceVec::ExtractScoreBits(
            keyBits, merged.ReinterpretCast<uint32_t>(), total);
        if (total == 1U) {
            Sync<HardEvent::V_S>(HardEvent::V_S);
            unionSources.SetValue(
                0U, static_cast<int32_t>(
                        sourceMask -
                        (keyBits.GetValue(0U) - MISS_KEY_BASE_BITS)));
            return 1U;
        }

        // Compare/GatherMask consume B32 vectors in 64-lane repeats.  Pad the
        // last repeat with equal zero key/predecessor pairs, so lanes outside
        // the merged miss prefix can never be marked unique.
        const uint32_t alignedTotal =
            (total + LIMtpC8ServiceVec::B32_VEC_ELM_NUM - 1U) /
            LIMtpC8ServiceVec::B32_VEC_ELM_NUM * LIMtpC8ServiceVec::B32_VEC_ELM_NUM;
        const uint32_t tail = alignedTotal - total;
        if (tail > 0U) {
            // `total` is an arbitrary sum of route miss counts and therefore
            // is not necessarily 32-byte aligned.  A vector Duplicate
            // starting at keyBits[total] faults on C220 for such workloads.
            Sync<HardEvent::V_S>(HardEvent::V_S);
            for (uint32_t index = total; index < alignedTotal; ++index) {
                keyBits.SetValue(index, 0U);
            }
            Sync<HardEvent::S_V>(HardEvent::S_V);
        }

        // Gather a one-element-shifted predecessor row.  Gather offsets are
        // byte offsets: [0, 0, 4, 8, ...].
        LocalTensor<int32_t> predecessorOffsets =
            scratch.ReinterpretCast<int32_t>()[CAPACITY];
        ArithProgression(predecessorOffsets, 0, 1, total);
        PipeBarrier<PIPE_V>();
        Adds(predecessorOffsets, predecessorOffsets, -1, total);
        PipeBarrier<PIPE_V>();
        Relu(predecessorOffsets, predecessorOffsets, total);
        PipeBarrier<PIPE_V>();
        Muls(predecessorOffsets, predecessorOffsets,
             static_cast<int32_t>(sizeof(uint32_t)), total);
        PipeBarrier<PIPE_V>();

        LocalTensor<uint32_t> predecessorBits =
            merged.ReinterpretCast<uint32_t>();
        // Reinterpret as float to use the same proven C220 Gather overload as
        // the existing kernels; the 32-bit key payload is copied bit-for-bit.
        Gather(predecessorBits.ReinterpretCast<float>(),
               keyBits.ReinterpretCast<float>(),
               predecessorOffsets.ReinterpretCast<uint32_t>(), 0U, total);
        PipeBarrier<PIPE_V>();

        // Make lane 0 distinct so it is always retained.  Writing that one
        // sentinel directly is both cheaper and less error-prone than
        // constructing a vector [1, 0, 0, ...].  In particular, the latter
        // exposed a lane-1 dependency hazard on C220 and could turn an equal
        // first key pair into two unique keys.
        Sync<HardEvent::V_S>(HardEvent::V_S);
        predecessorBits.SetValue(0U, predecessorBits.GetValue(0U) + 1U);
        if (tail > 0U) {
            for (uint32_t index = total; index < alignedTotal; ++index) {
                predecessorBits.SetValue(index, 0U);
            }
        }
        Sync<HardEvent::S_V>(HardEvent::S_V);

        LocalTensor<uint8_t> uniqueMask =
            merged[CAPACITY].ReinterpretCast<uint8_t>();
        Compare(uniqueMask, keyBits.ReinterpretCast<float>(),
                predecessorBits.ReinterpretCast<float>(), CMPMODE::NE,
                alignedTotal);
        PipeBarrier<PIPE_V>();

        GatherMaskParams compactParams;
        compactParams.repeatTimes = 1;
        compactParams.src0BlockStride = 1;
        compactParams.src0RepeatStride = LIMtpC8ServiceVec::B32_VEC_REPEAT_STRIDE;
        compactParams.src1RepeatStride = LIMtpC8ServiceVec::B32_VEC_REPEAT_STRIDE;
        uint64_t uniqueCount = 0U;
        GatherMask(unionSources.ReinterpretCast<uint32_t>(), keyBits,
                   uniqueMask.ReinterpretCast<uint32_t>(), true, alignedTotal,
                   compactParams, uniqueCount);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>(HardEvent::V_S);

        const uint32_t count = static_cast<uint32_t>(uniqueCount);
        if (count == 0U || count > total) {
            // Defensive fallback for an unsupported/abnormal GatherMask
            // result.  It is not part of the steady target path.
            const uint32_t fallbackCount =
                ScalarDeduplicateKeys(keyBits, total, unionSources,
                                      sourceMask);
            if (captureOccurrences) {
                uint32_t unionIndex = 0U;
                uint32_t previousKey = keyBits.GetValue(0U);
                for (uint32_t index = 0U; index < total; ++index) {
                    const uint32_t key = keyBits.GetValue(index);
                    if (index != 0U && key != previousKey) {
                        ++unionIndex;
                        previousKey = key;
                    }
                    occurrences.SetValue(
                        index, (unionIndex << OCCURRENCE_UNION_SHIFT) |
                                   occurrences.GetValue(index));
                }
            }
            return fallbackCount;
        }
        Muls(unionSources, unionSources, -1, count);
        PipeBarrier<PIPE_V>();
        Adds(unionSources, unionSources, MissKeyDecodeBase(sourceMask), count);
        Sync<HardEvent::V_S>(HardEvent::V_S);

        // Equal source keys are adjacent in the merged list.  Attach their
        // compact union index to the producer's route/position payload once;
        // after eviction this is a direct unionDestinations gather map.
        if (captureOccurrences) {
            uint32_t unionIndex = 0U;
            uint32_t previousKey = keyBits.GetValue(0U);
            for (uint32_t index = 0U; index < total; ++index) {
                const uint32_t key = keyBits.GetValue(index);
                if (index != 0U && key != previousKey) {
                    ++unionIndex;
                    previousKey = key;
                }
                occurrences.SetValue(
                    index, (unionIndex << OCCURRENCE_UNION_SHIFT) |
                               occurrences.GetValue(index));
            }
        }
        return count;
    }

    __aicore__ inline void ReplaceHotSlot(uint64_t cacheBase, uint32_t victim, uint32_t incoming, int32_t slot)
    {
        cacheSlotsGm.SetValue(cacheBase + victim, INVALID_CACHE_SLOT);
        cacheSlotsGm.SetValue(cacheBase + incoming, slot);
    }

    __aicore__ inline uint32_t ApplyCandidateUpdates(
        uint32_t actual, uint32_t cacheRow,
        uint32_t cacheTokenCount, uint32_t outputOffset,
        LocalTensor<float> pairs, uint32_t count,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations)
    {
        LocalTensor<uint32_t> pairBits = pairs.ReinterpretCast<uint32_t>();
        const uint64_t cacheBase =
            static_cast<uint64_t>(cacheRow) * sourceCapacity;
        uint32_t updated = 0U;
        for (uint32_t index = 0U; index < count; ++index) {
            const uint32_t payload = pairBits.GetValue(index * 2U + 1U);
            const uint32_t victimSource = payload & PACKED_SOURCE_MASK;
            const int32_t victimSlot =
                static_cast<int32_t>(payload >> PACKED_SOURCE_BITS);
            const int32_t missSourceValue =
                unionSources.GetValue(outputOffset + index);
            if (victimSource < offloadStart || victimSource >= actual || missSourceValue < 0 ||
                static_cast<uint32_t>(missSourceValue) < offloadStart ||
                static_cast<uint32_t>(missSourceValue) >= actual ||
                victimSlot < 0 ||
                static_cast<uint32_t>(victimSlot) >= cacheTokenCount) {
                break;
            }
            unionDestinations.SetValue(outputOffset + updated, victimSlot);
            ReplaceHotSlot(cacheBase, victimSource, static_cast<uint32_t>(missSourceValue), victimSlot);
            ++updated;
        }
        return updated;
    }

    // The mature payload remains [slot:15 | source_low17] for long sources.
    // The sort-key tag carries source_high4, allowing the final candidate to
    // recover both its complete source ID and the slot captured by the same
    // MTE2 cache-row load that qualified it as an eviction candidate.  This
    // deliberately avoids a second scalar GM pool lookup after sorting.
    // Validation is two-phase: no cache row update occurs until every selected
    // victim and incoming source has a legal mapping.
    __aicore__ inline uint32_t ApplyLongCandidateUpdates(
        uint32_t actual, uint32_t cacheRow,
        uint32_t cacheTokenCount, uint32_t outputOffset,
        LocalTensor<float> pairs, uint32_t count,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations)
    {
        LocalTensor<uint32_t> pairBits = pairs.ReinterpretCast<uint32_t>();
        const uint64_t cacheBase =
            static_cast<uint64_t>(cacheRow) * sourceCapacity;

        // Phase 1: resolve and validate all slots without touching the pool.
        // unionDestinations is the final output buffer as well as temporary
        // storage for this bounded (<= CAPACITY) selected-victim list.
        for (uint32_t index = 0U; index < count; ++index) {
            const uint32_t keyBits = pairBits.GetValue(index * 2U);
            const uint32_t payload = pairBits.GetValue(index * 2U + 1U);
            const uint32_t victimSource =
                DecodeLongEvictSource(keyBits, payload);
            const int32_t missSourceValue =
                unionSources.GetValue(outputOffset + index);
            if (victimSource < offloadStart || victimSource >= actual || missSourceValue < 0 ||
                static_cast<uint32_t>(missSourceValue) < offloadStart ||
                static_cast<uint32_t>(missSourceValue) >= actual) {
                return 0U;
            }
            const int32_t victimSlot = static_cast<int32_t>(
                payload >> PACKED_SOURCE_BITS);
            if (victimSlot < 0 ||
                static_cast<uint32_t>(victimSlot) >= cacheTokenCount) {
                return 0U;
            }
            unionDestinations.SetValue(outputOffset + index, victimSlot);
        }

        // Phase 2: all mappings are known to be valid, so update atomically
        // with respect to validation failures from the first phase.
        for (uint32_t index = 0U; index < count; ++index) {
            const uint32_t victimSource = DecodeLongEvictSource(
                pairBits.GetValue(index * 2U),
                pairBits.GetValue(index * 2U + 1U));
            const int32_t missSourceValue =
                unionSources.GetValue(outputOffset + index);
            const int32_t victimSlot =
                unionDestinations.GetValue(outputOffset + index);
            ReplaceHotSlot(cacheBase, victimSource, static_cast<uint32_t>(missSourceValue), victimSlot);
        }
        return count;
    }

    __aicore__ inline bool SegmentContains(LocalTensor<int32_t> topkSources,
                                            uint32_t route, uint32_t begin,
                                            uint32_t end, uint32_t source)
    {
        const uint32_t segmentEnd = end;
        LocalTensor<int32_t> row = topkSources[route * TOPK];
        while (begin < end) {
            const uint32_t middle = (begin + end) >> 1U;
            const uint32_t current =
                static_cast<uint32_t>(row.GetValue(middle));
            if (current < source) {
                begin = middle + 1U;
            } else {
                end = middle;
            }
        }
        return begin < segmentEnd &&
               static_cast<uint32_t>(row.GetValue(begin)) == source;
    }

    __aicore__ inline bool IsProtectedTopk(LocalTensor<int32_t> topkSources,
                                           uint32_t source,
                                           const uint32_t lengths[ROUTES])
    {
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            if (SegmentContains(topkSources, route, 0U, lengths[route], source) ||
                SegmentContains(topkSources, route, lengths[route], TOPK, source)) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline bool IsProtectedTopkGeneral(
        LocalTensor<int32_t> topkSources, uint32_t source,
        const uint32_t lengths[MAX_ROUTES], uint32_t routeCount)
    {
        for (uint32_t route = 0U; route < routeCount; ++route) {
            if (SegmentContains(topkSources, route, 0U, lengths[route],
                                source) ||
                SegmentContains(topkSources, route, lengths[route], TOPK,
                                source)) {
                return true;
            }
        }
        return false;
    }

    // If vector cutoff protection leaves too few victims, check candidates
    // in the raw cutoff bucket against the exact four sorted TopK rows.
    __aicore__ inline uint32_t AppendThresholdTieFallback(
        uint32_t batch, uint32_t offloadEnd, uint32_t cacheRow,
        uint32_t cacheTokenCount, const uint32_t lengths[ROUTES],
        const float thresholds[ROUTES], uint32_t written, uint32_t required,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<float> fallbackStorage)
    {
        if (written >= required) {
            return written;
        }
        LocalTensor<int32_t> allTopkSources =
            fallbackStorage.ReinterpretCast<int32_t>();
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            const uint64_t rowOffset =
                (static_cast<uint64_t>(batch) * ROUTES + route) * TOPK;
            DataCopyPad(
                allTopkSources[route * TOPK], topkSourcesGm[rowOffset],
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(TOPK * sizeof(int32_t)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        const uint64_t cacheBase = static_cast<uint64_t>(cacheRow) * sourceCapacity;
        const uint64_t requestRoute = static_cast<uint64_t>(batch) * ROUTES;
        const bool longSource = SourceMaskForLength(actualSeqLengthsKeyGm.GetValue(batch)) == LONG_SOURCE_MASK;
        float upperThresholds[ROUTES];
        float lowerThresholds[ROUTES];
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            upperThresholds[route] = ProtectionThresholdBound(thresholds[route], longSource, true);
            lowerThresholds[route] = ProtectionThresholdBound(thresholds[route], longSource, false);
        }
        for (uint32_t source = offloadStart; source < offloadEnd && written < required; ++source) {
            const int32_t slot = cacheSlotsGm.GetValue(cacheBase + source);
            if (slot < 0 || static_cast<uint32_t>(slot) >= cacheTokenCount) {
                continue;
            }
            bool above = false;
            bool tied = false;
            for (uint32_t route = 0U; route < ROUTES; ++route) {
                const float score = scoreScratchGm.GetValue(
                    (requestRoute + route) * scoreStride + source);
                if (score > upperThresholds[route]) {
                    above = true;
                    break;
                }
                tied = tied || score >= lowerThresholds[route];
            }
            if (above || !tied ||
                IsProtectedTopk(allTopkSources, source, lengths)) {
                continue;
            }
            const int32_t missSource = unionSources.GetValue(written);
            if (missSource < 0 || static_cast<uint32_t>(missSource) < offloadStart ||
                static_cast<uint32_t>(missSource) >= offloadEnd) {
                continue;
            }
            cacheSlotsGm.SetValue(cacheBase + source, INVALID_CACHE_SLOT);
            cacheSlotsGm.SetValue(cacheBase +
                                      static_cast<uint32_t>(missSource),
                                  slot);
            unionDestinations.SetValue(written, slot);
            ++written;
        }
        return written;
    }

    // Runtime-route counterpart of AppendThresholdTieFallback.  This is only
    // entered when conservative threshold masking leaves too few candidates;
    // the common path remains entirely vectorized.
    __aicore__ inline uint32_t AppendGeneralThresholdTieFallback(
        uint32_t queryStart, uint32_t routeCount, uint32_t offloadEnd,
        uint32_t cacheRow, uint32_t cacheTokenCount,
        const uint32_t lengths[MAX_ROUTES],
        const float thresholds[MAX_ROUTES], uint32_t written,
        uint32_t required, LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<float> fallbackStorage, bool longSource)
    {
        if (written >= required) {
            return written;
        }
        const bool useLocalTopk = routeCount <= LOCAL_MAX_ROUTES;
        LocalTensor<int32_t> allTopkSources =
            fallbackStorage.ReinterpretCast<int32_t>();
        if (useLocalTopk) {
            for (uint32_t route = 0U; route < routeCount; ++route) {
                const uint64_t rowOffset =
                    static_cast<uint64_t>(queryStart + route) * TOPK;
                DataCopyPad(
                    allTopkSources[route * TOPK], topkSourcesGm[rowOffset],
                    AscendC::DataCopyExtParams{
                        1, static_cast<uint32_t>(TOPK * sizeof(int32_t)),
                        0, 0, 0},
                    AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        }
        const uint64_t cacheBase =
            static_cast<uint64_t>(cacheRow) * sourceCapacity;
        float upperThresholds[MAX_ROUTES];
        float lowerThresholds[MAX_ROUTES];
        for (uint32_t route = 0U; route < routeCount; ++route) {
            upperThresholds[route] = ProtectionThresholdBound(thresholds[route], longSource, true);
            lowerThresholds[route] = ProtectionThresholdBound(thresholds[route], longSource, false);
        }
        for (uint32_t source = offloadStart;
             source < offloadEnd && written < required; ++source) {
            const int32_t slot = cacheSlotsGm.GetValue(cacheBase + source);
            if (slot < 0 || static_cast<uint32_t>(slot) >= cacheTokenCount) {
                continue;
            }
            bool above = false;
            bool tied = false;
            for (uint32_t route = 0U; route < routeCount; ++route) {
                const float score = scoreScratchGm.GetValue(
                    static_cast<uint64_t>(queryStart + route) * scoreStride +
                    source);
                if (score > upperThresholds[route]) {
                    above = true;
                    break;
                }
                tied = tied || score >= lowerThresholds[route];
            }
            const bool protectedTopk = useLocalTopk
                ? IsProtectedTopkGeneral(allTopkSources, source, lengths,
                                         routeCount)
                : TopkContains(queryStart, queryStart + routeCount,
                               static_cast<int32_t>(source));
            if (above || !tied || protectedTopk) {
                continue;
            }
            const int32_t missSource = unionSources.GetValue(written);
            if (missSource < 0 || static_cast<uint32_t>(missSource) < offloadStart ||
                static_cast<uint32_t>(missSource) >= offloadEnd) {
                continue;
            }
            cacheSlotsGm.SetValue(cacheBase + source, INVALID_CACHE_SLOT);
            cacheSlotsGm.SetValue(
                cacheBase + static_cast<uint32_t>(missSource), slot);
            unionDestinations.SetValue(written, slot);
            ++written;
        }
        return written;
    }

    __aicore__ inline uint32_t FindGeneralEvictSlotsAndUpdateCache(
        uint32_t queryStart, uint32_t routeCount, uint32_t offloadEnd,
        uint32_t cacheTokenCount, uint32_t cacheRow, uint32_t count,
        const uint32_t lengths[MAX_ROUTES],
        LocalTensor<float> input, LocalTensor<float> accumulator,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations, bool longSource)
    {
        if (count == 0U) {
            return 0U;
        }
        const uint32_t firstChunk = offloadStart / EVICT_CHUNK;
        const uint32_t chunks =
            (offloadEnd + EVICT_CHUNK - 1U) / EVICT_CHUNK - firstChunk;
        if (chunks == 0U) {
            return 0U;
        }
        const uint32_t startChunk =
            HashEvictScanSeed(offloadEnd, cacheRow) % chunks;
        LocalTensor<float> chunkPair = input;
        LocalTensor<float> scratch = input[EVICT_PAIR_WORDS];
        LocalTensor<float> mergeTmp =
            input[EVICT_PAIR_WORDS + GENERAL_EVICT_SCRATCH_FLOATS];

        LocalTensor<float> thresholdLocal = mergeTmp;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            DataCopyPad(
                thresholdLocal[route * 8U],
                thresholdScratchGm[
                    static_cast<uint64_t>(queryStart + route) *
                    THRESHOLD_STRIDE],
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{true, 0, 7U, 0.0F});
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        float thresholds[MAX_ROUTES] = {0.0F};
        for (uint32_t route = 0U; route < routeCount; ++route) {
            thresholds[route] = thresholdLocal.GetValue(route * 8U);
        }

        if (count <= EVICT_CHUNK) {
            Duplicate(accumulator, INVALID_EVICT_KEY, EVICT_PAIR_WORDS);
            PipeBarrier<PIPE_V>();
            bool found = false;
            for (uint32_t scan = 0U; scan < chunks; ++scan) {
                const uint32_t tileStart = (firstChunk + (startChunk + scan) % chunks) * EVICT_CHUNK;
                const uint32_t start = LIMtpC8Common::Max(tileStart, offloadStart);
                const uint32_t valid = LIMtpC8Common::Min(tileStart + EVICT_CHUNK, offloadEnd) - start;
                BuildGeneralEvictCandidateChunk(
                    queryStart, routeCount, cacheRow, start, valid,
                    thresholds, chunkPair, scratch, longSource);
                LIMtpC8ServiceVec::MergeSort(accumulator, EVICT_CHUNK, chunkPair,
                                        EVICT_CHUNK, mergeTmp);
                Sync<HardEvent::V_S>(HardEvent::V_S);
                if (accumulator.GetValue((count - 1U) * 2U) >
                    EVICT_STOP_KEY) {
                    found = true;
                    break;
                }
            }
            const uint32_t vectorCount = found
                                             ? count
                                             : ValidCandidatePrefix(
                                                   accumulator, count);
            const uint32_t updated = longSource
                ? ApplyLongCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, 0U, accumulator,
                    vectorCount, unionSources, unionDestinations)
                : ApplyCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, 0U, accumulator,
                    vectorCount, unionSources, unionDestinations);
            return AppendGeneralThresholdTieFallback(
                queryStart, routeCount, offloadEnd, cacheRow, cacheTokenCount,
                lengths, thresholds, updated, count, unionSources,
                unionDestinations, input, longSource);
        }

        uint32_t written = 0U;
        for (uint32_t scan = 0U; scan < chunks && written < count; ++scan) {
            const uint32_t tileStart = (firstChunk + (startChunk + scan) % chunks) * EVICT_CHUNK;
            const uint32_t start = LIMtpC8Common::Max(tileStart, offloadStart);
            const uint32_t valid = LIMtpC8Common::Min(tileStart + EVICT_CHUNK, offloadEnd) - start;
            BuildGeneralEvictCandidateChunk(
                queryStart, routeCount, cacheRow, start, valid, thresholds,
                chunkPair, scratch, longSource);
            Sync<HardEvent::V_S>(HardEvent::V_S);
            const uint32_t remaining = count - written;
            const uint32_t capacity = remaining < EVICT_CHUNK
                                          ? remaining
                                          : EVICT_CHUNK;
            const uint32_t take =
                ValidCandidatePrefix(chunkPair, capacity);
            const uint32_t updated = longSource
                ? ApplyLongCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, written, chunkPair,
                    take, unionSources, unionDestinations)
                : ApplyCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, written, chunkPair,
                    take, unionSources, unionDestinations);
            written += updated;
        }
        return AppendGeneralThresholdTieFallback(
            queryStart, routeCount, offloadEnd, cacheRow, cacheTokenCount,
            lengths, thresholds, written, count, unionSources,
            unionDestinations, input, longSource);
    }

    __aicore__ inline uint32_t FindEvictSlotsAndUpdateCache(
        uint32_t batch, uint32_t offloadEnd, uint32_t cacheTokenCount,
        uint32_t cacheRow, uint32_t count,
        const uint32_t lengths[ROUTES],
        LocalTensor<float> input, LocalTensor<float> accumulator,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations)
    {
        if (count == 0U) {
            return 0U;
        }
        const bool longSource = SourceMaskForLength(actualSeqLengthsKeyGm.GetValue(batch)) == LONG_SOURCE_MASK;
        const uint32_t firstChunk = offloadStart / EVICT_CHUNK;
        const uint32_t chunks = (offloadEnd + EVICT_CHUNK - 1U) / EVICT_CHUNK - firstChunk;
        if (chunks == 0U) {
            return 0U;
        }
        const uint32_t startChunk = HashEvictScanSeed(offloadEnd, cacheRow) % chunks;
        LocalTensor<float> chunkPair = input;
        LocalTensor<float> scratch = input[EVICT_PAIR_WORDS];
        // BuildEvictCandidateChunk uses 6144 floats from scratch.  Keep the
        // two-list merge output disjoint from both the chunk and its scratch.
        LocalTensor<float> mergeTmp = input[EVICT_PAIR_WORDS + EVICT_SCRATCH_FLOATS];

        // Thresholds are produced by whichever AIV owns each final TopK row,
        // while this request's eviction scan always runs on one even AIV.
        // Fetch the four strided values through MTE2 after the kernel-wide
        // barrier.  This avoids stale scalar-cache lines across invocations
        // and makes the producer-MTE3 -> SyncAll -> consumer-MTE2 dependency
        // explicit.
        LocalTensor<float> thresholdLocal = mergeTmp;
        const uint64_t requestRoute = static_cast<uint64_t>(batch) * ROUTES;
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            DataCopyPad(
                thresholdLocal[route * 8U],
                thresholdScratchGm[(requestRoute + route) * THRESHOLD_STRIDE],
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                AscendC::DataCopyPadExtParams<float>{true, 0, 7U, 0.0F});
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        float thresholds[ROUTES];
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            thresholds[route] = thresholdLocal.GetValue(route * 8U);
        }

        if (count <= EVICT_CHUNK) {
            Duplicate(accumulator, INVALID_EVICT_KEY, EVICT_PAIR_WORDS);
            PipeBarrier<PIPE_V>();
            bool found = false;
            for (uint32_t scan = 0U; scan < chunks; ++scan) {
                const uint32_t tileStart = (firstChunk + (startChunk + scan) % chunks) * EVICT_CHUNK;
                const uint32_t start = LIMtpC8Common::Max(tileStart, offloadStart);
                const uint32_t valid = LIMtpC8Common::Min(tileStart + EVICT_CHUNK, offloadEnd) - start;
                BuildEvictCandidateChunk(static_cast<uint32_t>(requestRoute), cacheRow, start, valid,
                                         thresholds, chunkPair, scratch,
                                         longSource);
                LIMtpC8ServiceVec::MergeSort(accumulator, EVICT_CHUNK, chunkPair,
                                        EVICT_CHUNK, mergeTmp);
                Sync<HardEvent::V_S>(HardEvent::V_S);
                if (accumulator.GetValue((count - 1U) * 2U) >
                    EVICT_STOP_KEY) {
                    found = true;
                    break;
                }
            }
            const uint32_t vectorCount = found
                                             ? count
                                             : ValidCandidatePrefix(accumulator, count);
            const uint32_t updated = longSource
                ? ApplyLongCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, 0U, accumulator,
                    vectorCount, unionSources, unionDestinations)
                : ApplyCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, 0U, accumulator,
                    vectorCount, unionSources, unionDestinations);
            const uint32_t finalCount = AppendThresholdTieFallback(
                batch, offloadEnd, cacheRow, cacheTokenCount, lengths, thresholds,
                updated, count, unionSources, unionDestinations, input);
            return finalCount;
        }

        // Large union misses are correctness boundaries rather than the
        // steady-decode target.  Keep each 512-token block vectorized and
        // sorted, and append its legal unique slots to the local union map.
        // Source chunks are disjoint and a valid cache row owns each slot once.
        uint32_t written = 0U;
        for (uint32_t scan = 0U; scan < chunks && written < count; ++scan) {
            const uint32_t tileStart = (firstChunk + (startChunk + scan) % chunks) * EVICT_CHUNK;
            const uint32_t start = LIMtpC8Common::Max(tileStart, offloadStart);
            const uint32_t valid = LIMtpC8Common::Min(tileStart + EVICT_CHUNK, offloadEnd) - start;
            BuildEvictCandidateChunk(static_cast<uint32_t>(requestRoute), cacheRow, start, valid,
                                     thresholds, chunkPair, scratch,
                                     longSource);
            Sync<HardEvent::V_S>(HardEvent::V_S);
            const uint32_t remaining = count - written;
            const uint32_t capacity = remaining < EVICT_CHUNK
                                          ? remaining
                                          : EVICT_CHUNK;
            const uint32_t take = ValidCandidatePrefix(chunkPair, capacity);
            const uint32_t updated = longSource
                ? ApplyLongCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, written, chunkPair,
                    take, unionSources, unionDestinations)
                : ApplyCandidateUpdates(
                    offloadEnd, cacheRow, cacheTokenCount, written, chunkPair,
                    take, unionSources, unionDestinations);
            if (updated != 0U) {
                written += updated;
            }
        }
        const uint32_t finalCount = AppendThresholdTieFallback(
            batch, offloadEnd, cacheRow, cacheTokenCount, lengths, thresholds,
            written, count, unionSources, unionDestinations, input);
        return finalCount;
    }

    // The LI owner tagged every merged miss occurrence with its final route
    // and miss-prefix position.  Distribute assigned union slots through that
    // compact map, avoiding four topk_src_ids GM reads and four source joins.
    __aicore__ inline void PrepareTopkRows(
        uint32_t total, uint32_t unionCount,
        LocalTensor<uint32_t> occurrences,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<float> destinationStorage)
    {
        if (unionCount == 0U) {
            return;
        }
        LocalTensor<int32_t> allDestinations =
            destinationStorage.ReinterpretCast<int32_t>();
        for (uint32_t index = 0U; index < total; ++index) {
            const uint32_t occurrence = occurrences.GetValue(index);
            const uint32_t unionIndex =
                occurrence >> OCCURRENCE_UNION_SHIFT;
            const uint32_t route =
                (occurrence >> ROUTE_POSITION_BITS) & OCCURRENCE_ROUTE_MASK;
            const uint32_t position = occurrence & ROUTE_POSITION_MASK;
            const int32_t destination = unionIndex < unionCount
                                            ? unionDestinations.GetValue(unionIndex)
                                            : -1;
            allDestinations.SetValue(route * TOPK + position, destination);
        }
    }

    __aicore__ inline void PrepareTopkRowsFallback(
        uint32_t batch, const uint32_t lengths[ROUTES], uint32_t unionCount,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<float> sourceStorage,
        LocalTensor<float> destinationStorage)
    {
        LocalTensor<int32_t> allSources =
            sourceStorage.ReinterpretCast<int32_t>();
        LocalTensor<int32_t> allDestinations =
            destinationStorage.ReinterpretCast<int32_t>();
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            if (lengths[route] == 0U) {
                continue;
            }
            const uint64_t rowOffset =
                (static_cast<uint64_t>(batch) * ROUTES + route) * TOPK;
            DataCopyPad(
                allSources[route * TOPK], topkSourcesGm[rowOffset],
                AscendC::DataCopyExtParams{
                    1, static_cast<uint32_t>(lengths[route] * sizeof(int32_t)),
                    0, 0, 0},
                AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            LocalTensor<int32_t> rowSources = allSources[route * TOPK];
            LocalTensor<int32_t> rowDestinations =
                allDestinations[route * TOPK];
            uint32_t unionCursor = 0U;
            for (uint32_t miss = 0U; miss < lengths[route]; ++miss) {
                const int32_t source = rowSources.GetValue(miss);
                while (unionCursor < unionCount &&
                       unionSources.GetValue(unionCursor) < source) {
                    ++unionCursor;
                }
                const int32_t destination =
                    unionCursor < unionCount &&
                            unionSources.GetValue(unionCursor) == source
                        ? unionDestinations.GetValue(unionCursor)
                        : -1;
                rowDestinations.SetValue(miss, destination);
            }
        }
    }

    // All caller-visible union/update outputs are independent until the
    // request-local computation is complete.  Publish them under one MTE3
    // fence instead of serializing miss sources, destinations, count, and
    // four TopK prefixes separately.
    __aicore__ inline void PublishFinalOutputs(
        uint32_t batch, const uint32_t lengths[ROUTES], uint32_t count,
        LocalTensor<int32_t> countLocal,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<float> topkDestinationStorage)
    {
        countLocal.SetValue(0, static_cast<int32_t>(count));
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            countLocal.SetValue(ROUTE_COUNT_STRIDE + route,
                                static_cast<int32_t>(lengths[route]));
        }
        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (count != 0U) {
            const uint64_t unionOffset =
                static_cast<uint64_t>(batch) * MISS_CAPACITY;
            const uint16_t unionBytes =
                static_cast<uint16_t>(count * sizeof(int32_t));
            DataCopyPad(missSourcesGm[unionOffset], unionSources,
                        {1, unionBytes, 0, 0});
            DataCopyPad(missDestinationsGm[unionOffset], unionDestinations,
                        {1, unionBytes, 0, 0});

            LocalTensor<int32_t> allDestinations =
                topkDestinationStorage.ReinterpretCast<int32_t>();
            for (uint32_t route = 0U; route < ROUTES; ++route) {
                if (lengths[route] == 0U) {
                    continue;
                }
                const uint64_t rowOffset =
                    (static_cast<uint64_t>(batch) * ROUTES + route) * TOPK;
                DataCopyPad(
                    topkDestinationsGm[rowOffset],
                    allDestinations[route * TOPK],
                    {1, static_cast<uint16_t>(lengths[route] * sizeof(int32_t)),
                     0, 0});
            }
        }
        DataCopyPad(countsGm[batch], countLocal,
                    {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        DataCopyPad(topkMissCountsGm[batch * ROUTES],
                    countLocal[ROUTE_COUNT_STRIDE],
                    {1, static_cast<uint16_t>(ROUTES * sizeof(int32_t)),
                     0, 0});
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline LocalTensor<uint16_t> GatherMixedBitmapBits(LocalTensor<uint32_t> indices,
                                                                LocalTensor<uint32_t> bitmap,
                                                                LocalTensor<int32_t> scratch,
                                                                uint32_t count)
    {
        auto offsets = scratch[MIXED_VICTIM_CHUNK].ReinterpretCast<uint32_t>();
        auto word = scratch[3U * MIXED_VICTIM_CHUNK];
        auto bit = scratch[4U * MIXED_VICTIM_CHUNK];
        auto bitTable = scratch[7U * MIXED_VICTIM_CHUNK];
        ShiftRight(offsets, indices, 5U, count);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsets, offsets, 2U, count);
        PipeBarrier<PIPE_V>();
        Gather(word.ReinterpretCast<float>(), bitmap.ReinterpretCast<float>(), offsets, 0U, count);
        PipeBarrier<PIPE_V>();
        // Keep the low five bits and convert the table index to a byte offset.
        ShiftLeft(offsets, indices, 27U, count);
        PipeBarrier<PIPE_V>();
        ShiftRight(offsets, offsets, 25U, count);
        PipeBarrier<PIPE_V>();
        Gather(bit.ReinterpretCast<float>(), bitTable.ReinterpretCast<float>(), offsets, 0U, count);
        PipeBarrier<PIPE_V>();
        auto wordHalves = word.ReinterpretCast<uint16_t>();
        And(wordHalves, wordHalves, bit.ReinterpretCast<uint16_t>(), 2U * count);
        PipeBarrier<PIPE_V>();
        return wordHalves;
    }

    __aicore__ inline LocalTensor<int32_t> LocalMixedMissSources()
    {
        return pairInBuf.Get<float>().ReinterpretCast<int32_t>()[CAPACITY];
    }

    __aicore__ inline LocalTensor<int32_t> LocalMixedMissSlots()
    {
        return pairInBuf.Get<float>().ReinterpretCast<int32_t>();
    }

    __aicore__ inline int32_t MixedMissSourceAt(uint64_t missBase, uint32_t index, bool localMisses)
    {
        return localMisses ? LocalMixedMissSources().GetValue(index)
                           : missSourcesGm.GetValue(missBase + index);
    }

    __aicore__ inline bool ValidateMixedMissSources(uint64_t bitmapBase, uint64_t missBase,
                                                    uint32_t actual, uint32_t unionCount, bool localMisses)
    {
        if (unionCount == 0U) {
            return true;
        }
        // Both union builders emit sorted source IDs, so endpoints bound the
        // entire list before any ID is used to address the offload bitmap.
        if (MixedMissSourceAt(missBase, 0, localMisses) < 0 ||
            static_cast<uint32_t>(MixedMissSourceAt(missBase, unionCount - 1U, localMisses)) >= actual) {
            return false;
        }
        constexpr uint32_t windowWords = MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS;
        constexpr uint32_t windowBlocks = windowWords * 32U;
        constexpr uint32_t repeat = LIMtpC8ServiceVec::B32_VEC_ELM_NUM;
        constexpr uint32_t dmaAlign = 32U / sizeof(int32_t);
        auto scratch = pairOutBuf.Get<float>().ReinterpretCast<int32_t>();
        auto indices = scratch.ReinterpretCast<uint32_t>();
        auto mask = scratch[6U * MIXED_VICTIM_CHUNK].ReinterpretCast<uint8_t>();
        auto bitTable = scratch[7U * MIXED_VICTIM_CHUNK].ReinterpretCast<uint32_t>();
        auto laneOffsets = scratch[5U * MIXED_VICTIM_CHUNK];
        for (uint32_t bit = 0U; bit < 32U; ++bit) {
            bitTable.SetValue(bit, 1U << bit);
        }
        Sync<HardEvent::S_V>(HardEvent::S_V);
        if (localMisses) {
            ArithProgression(laneOffsets, 0, static_cast<int32_t>(sizeof(int32_t)), MIXED_VICTIM_CHUNK);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t start = 0U; start < unionCount;) {
            const int32_t first = MixedMissSourceAt(missBase, start, localMisses);
            const uint32_t window = (static_cast<uint32_t>(first) >> kvBlockShift) / windowBlocks;
            const uint32_t sourceLimit = ((window + 1U) * windowBlocks) << kvBlockShift;
            uint32_t end = LIMtpC8Common::Min(start + MIXED_VICTIM_CHUNK, unionCount);
            if (static_cast<uint32_t>(MixedMissSourceAt(missBase, end - 1U, localMisses)) >= sourceLimit) {
                uint32_t low = start + 1U;
                while (low < end) {
                    const uint32_t mid = low + (end - low) / 2U;
                    if (static_cast<uint32_t>(MixedMissSourceAt(missBase, mid, localMisses)) < sourceLimit) {
                        low = mid + 1U;
                    } else {
                        end = mid;
                    }
                }
            }
            const uint32_t count = end - start;
            const uint32_t aligned = (count + repeat - 1U) / repeat * repeat;
            // Replicate the first ID in the tail to keep every Gather offset
            // inside the same bitmap window, including on the final repeat.
            if (!localMisses && aligned != count) {
                Duplicate(scratch[aligned - repeat], first, repeat);
            }
            Sync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            auto bitmap = LoadMixedBitmap(bitmapBase, window * windowWords);
            if (!localMisses) {
                DataCopyPad(scratch, missSourcesGm[missBase + start],
                            AscendC::DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0},
                            AscendC::DataCopyPadExtParams<int32_t>{
                                true, 0, static_cast<uint8_t>((dmaAlign - count % dmaAlign) % dmaAlign), first});
            }
            Sync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            if (localMisses) {
                // Gather from an aligned base even when the next window
                // starts at an arbitrary position in the sorted list.
                auto offsets = scratch[MIXED_VICTIM_CHUNK];
                Adds(offsets, laneOffsets, static_cast<int32_t>(start * sizeof(int32_t)), aligned);
                PipeBarrier<PIPE_V>();
                Mins(offsets, offsets, static_cast<int32_t>((end - 1U) * sizeof(int32_t)), aligned);
                PipeBarrier<PIPE_V>();
                Gather(scratch.ReinterpretCast<float>(), LocalMixedMissSources().ReinterpretCast<float>(),
                       offsets.ReinterpretCast<uint32_t>(), 0U, aligned);
                PipeBarrier<PIPE_V>();
            }
            ShiftRight(indices, indices, kvBlockShift, aligned);
            PipeBarrier<PIPE_V>();
            Adds(scratch, scratch, -static_cast<int32_t>(window * windowBlocks), aligned);
            PipeBarrier<PIPE_V>();
            const auto bits = GatherMixedBitmapBits(indices, bitmap, scratch, aligned).ReinterpretCast<int32_t>();
            CompareScalar(mask, bits, 0, CMPMODE::EQ, aligned);
            Sync<HardEvent::V_S>(HardEvent::V_S);
            const auto invalid = mask.ReinterpretCast<uint32_t>();
            for (uint32_t word = 0U; word < aligned / 32U; ++word) {
                if (invalid.GetValue(word) != 0U) {
                    return false;
                }
            }
            Sync<HardEvent::S_V>(HardEvent::S_V);
            start = end;
        }
        return true;
    }

    __aicore__ inline bool ReserveMixedSlot(uint32_t slot)
    {
        auto reserved = occurrenceBuf.Get<uint32_t>()[OCCURRENCE_FAST_CAPACITY];
        const uint32_t word = slot >> 5U;
        const uint32_t bit = 1U << (slot & 31U);
        const uint32_t used = reserved.GetValue(word);
        if ((used & bit) != 0U) {
            return false;
        }
        reserved.SetValue(word, used | bit);
        return true;
    }

    __aicore__ inline void PublishMixedVictimSlots(uint64_t offset, LocalTensor<int32_t> slots, uint32_t count)
    {
        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(missDestinationsGm[offset], slots, {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0});
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void ApplyRankedMixedPairs(uint64_t bitmapBase, uint64_t missBase, uint64_t cacheBase,
                                                 uint32_t cacheCount, uint32_t missCount, uint32_t scoredEnd,
                                                 bool longSource, LocalTensor<float> pairs, uint32_t &written,
                                                 bool localMisses)
    {
        const uint32_t take = ValidCandidatePrefix(pairs, LIMtpC8Common::Min(missCount - written, EVICT_CHUNK));
        auto pairBits = pairs.ReinterpretCast<uint32_t>();
        auto victims = unionSourceBuf.Get<int32_t>()[MIXED_COMMIT_OFFSET];
        auto slots = localMisses ? LocalMixedMissSlots()[written] : victims[EVICT_CHUNK];
        uint32_t count = 0U;
        for (uint32_t i = 0U; i < take; ++i) {
            const uint32_t payload = pairBits.GetValue(i * 2U + 1U);
            const uint32_t source = longSource ? DecodeLongEvictSource(pairBits.GetValue(i * 2U), payload)
                                               : payload & PACKED_SOURCE_MASK;
            const uint32_t slot = payload >> PACKED_SOURCE_BITS;
            const uint32_t block = source >> kvBlockShift;
            if (source < scoredEnd && slot < cacheCount &&
                FindMixedBlock(bitmapBase, block, block + 1U, true) == block && ReserveMixedSlot(slot)) {
                victims.SetValue(count, static_cast<int32_t>(source));
                slots.SetValue(count, static_cast<int32_t>(slot));
                ++count;
            }
        }
        if (count != 0U) {
            auto incoming = localMisses ? LocalMixedMissSources()[written]
                                        : victims[2U * EVICT_CHUNK];
            if (!localMisses) {
                Sync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                DataCopyPad(incoming, missSourcesGm[missBase + written],
                            {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0}, {false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            }
            for (uint32_t i = 0U; i < count; ++i) {
                ReplaceHotSlot(cacheBase, static_cast<uint32_t>(victims.GetValue(i)),
                               static_cast<uint32_t>(incoming.GetValue(i)), slots.GetValue(i));
            }
            if (!localMisses) {
                PublishMixedVictimSlots(missBase + written, slots, count);
            }
            written += count;
        }
        Sync<HardEvent::S_V>(HardEvent::S_V);
    }

    __aicore__ inline bool IsMixedTopkMember(uint32_t source, uint32_t actual, uint32_t queryStart, uint32_t routes)
    {
        // Ignore the padded suffix of a short route when searching its
        // source-sorted Miss and Hit ranges.
        for (uint32_t route = 0U; route < routes; ++route) {
            const uint32_t visible = actual - routes + route + 1U;
            if (source < visible &&
                RouteContains(queryStart + route, static_cast<int32_t>(source), LIMtpC8Common::Min(visible, TOPK))) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline void AppendExactMixedVictims(uint64_t bitmapBase, uint64_t missBase,
                                                   uint32_t cacheRow, uint32_t actual, uint32_t cacheCount,
                                                   uint32_t missCount, uint32_t queryStart, uint32_t routes,
                                                   uint32_t &written, bool localMisses)
    {
        const uint64_t cacheBase = uint64_t(cacheRow) * sourceCapacity;
        auto slots = unionSourceBuf.Get<int32_t>();
        auto destinations = unionSourceBuf.Get<int32_t>()[MIXED_COMMIT_OFFSET];
        auto reserved = occurrenceBuf.Get<uint32_t>()[OCCURRENCE_FAST_CAPACITY];
        for (uint32_t end = 0U; end < actual && written < missCount;) {
            const uint32_t begin = NextOffloadedRun(bitmapBase, actual, end);
            for (uint32_t start = begin; start < end && written < missCount; start += MIXED_VICTIM_CHUNK) {
                const uint32_t count = LIMtpC8Common::Min(end - start, MIXED_VICTIM_CHUNK);
                Sync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                DataCopyPad(slots, cacheSlotsGm[cacheBase + start],
                            {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0}, {false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                const uint32_t chunkStart = written;
                auto outputSlots = localMisses ? LocalMixedMissSlots()[chunkStart] : destinations;
                for (uint32_t i = 0U; i < count && written < missCount; ++i) {
                    const auto slot = static_cast<uint32_t>(slots.GetValue(i));
                    const uint32_t source = start + i;
                    if (slot < cacheCount && (reserved.GetValue(slot >> 5U) & (1U << (slot & 31U))) == 0U &&
                        !IsMixedTopkMember(source, actual, queryStart, routes) && ReserveMixedSlot(slot)) {
                        const auto incoming = static_cast<uint32_t>(MixedMissSourceAt(missBase, written, localMisses));
                        ReplaceHotSlot(cacheBase, source, incoming, static_cast<int32_t>(slot));
                        outputSlots.SetValue(written - chunkStart, static_cast<int32_t>(slot));
                        ++written;
                    }
                }
                if (!localMisses && written != chunkStart) {
                    PublishMixedVictimSlots(missBase + chunkStart, destinations, written - chunkStart);
                }
            }
        }
    }

    __aicore__ inline uint32_t FindAndApplyMixedVictims(uint64_t bitmapBase, uint64_t missBase,
                                                   uint32_t cacheRow, uint32_t actual, uint32_t cacheCount,
                                                   uint32_t missCount, uint32_t queryStart, uint32_t routes,
                                                   bool localMisses)
    {
        if (missCount == 0U) {
            return 0U;
        }
        const uint64_t cacheBase = uint64_t(cacheRow) * sourceCapacity;
        constexpr uint32_t lanes = LIMtpC8ServiceVec::B32_VEC_ELM_NUM;
        // Rank sources in the shared causal prefix. The exact membership
        // pass can also use the partial vector and the per-route causal tail.
        const uint32_t scoredEnd = (actual - routes + 1U) / lanes * lanes;
        const uint32_t chunks = (scoredEnd + EVICT_CHUNK - 1U) / EVICT_CHUNK;
        const uint32_t startChunk = chunks == 0U ? 0U : HashEvictScanSeed(actual, cacheRow) % chunks;
        const bool longSource = SourceMaskForLength(actual) == LONG_SOURCE_MASK;
        const bool mergeCandidates = missCount <= EVICT_CHUNK;
        auto chunkPair = pairOutBuf.Get<float>();
        auto scratch = chunkPair[EVICT_PAIR_WORDS];
        auto mergeTmp = scratch[GENERAL_EVICT_SCRATCH_FLOATS];
        auto accumulator = unionSourceBuf.Get<float>();
        static_assert(EVICT_PAIR_WORDS <= FIRST_DECODE_LIST_CHUNK,
                      "ranked mixed accumulator must stay clear of the offload bitmap");

        // The final TopK owner can differ from the eviction owner. Read its
        // threshold rows through MTE2 after the outer kernel barrier.
        DataCopy(mergeTmp, thresholdScratchGm[uint64_t(queryStart) * THRESHOLD_STRIDE],
                 routes * THRESHOLD_STRIDE);
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        float thresholds[MAX_ROUTES];
        for (uint32_t route = 0U; route < routes; ++route) {
            thresholds[route] = mergeTmp.GetValue(route * THRESHOLD_STRIDE);
        }
        Sync<HardEvent::S_V>(HardEvent::S_V);
        Duplicate(occurrenceBuf.Get<int32_t>()[OCCURRENCE_FAST_CAPACITY], 0, MIXED_RESERVED_SLOT_WORDS);
        if (mergeCandidates) {
            Duplicate(accumulator, INVALID_EVICT_KEY, EVICT_PAIR_WORDS);
        }
        PipeBarrier<PIPE_V>();

        uint32_t written = 0U;
        for (uint32_t scan = 0U; scan < chunks; ++scan) {
            const uint32_t start = ((startChunk + scan) % chunks) * EVICT_CHUNK;
            const uint32_t end = LIMtpC8Common::Min(start + EVICT_CHUNK, scoredEnd);
            const uint32_t blockEnd = ((end - 1U) >> kvBlockShift) + 1U;
            if (FindMixedBlock(bitmapBase, start >> kvBlockShift, blockEnd, true) == blockEnd) {
                continue;
            }
            Sync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            if (routes == ROUTES) {
                BuildEvictCandidateChunk(queryStart, cacheRow, start, end - start,
                                         thresholds, chunkPair, scratch, longSource);
            } else {
                BuildGeneralEvictCandidateChunk(queryStart, routes, cacheRow, start, end - start,
                                                thresholds, chunkPair, scratch, longSource);
            }
            if (mergeCandidates) {
                LIMtpC8ServiceVec::MergeSort(accumulator, EVICT_CHUNK, chunkPair, EVICT_CHUNK, mergeTmp);
                Sync<HardEvent::V_S>(HardEvent::V_S);
                if (accumulator.GetValue((missCount - 1U) * 2U) > EVICT_STOP_KEY) {
                    break;
                }
                Sync<HardEvent::S_V>(HardEvent::S_V);
            } else {
                Sync<HardEvent::V_S>(HardEvent::V_S);
                ApplyRankedMixedPairs(bitmapBase, missBase, cacheBase, cacheCount, missCount,
                                      scoredEnd, longSource, chunkPair, written, localMisses);
                if (written == missCount) {
                    return written;
                }
            }
        }
        Sync<HardEvent::V_S>(HardEvent::V_S);
        if (mergeCandidates) {
            ApplyRankedMixedPairs(bitmapBase, missBase, cacheBase, cacheCount, missCount,
                                  scoredEnd, longSource, accumulator, written, localMisses);
        }
        if (written < missCount) {
            AppendExactMixedVictims(bitmapBase, missBase, cacheRow, actual, cacheCount,
                                    missCount, queryStart, routes, written, localMisses);
        }
        return written;
    }

    __aicore__ inline bool BuildMixedFirstFillUnion(uint32_t queryStart, uint32_t routes, uint32_t actual,
                                               uint32_t cacheCount, uint64_t missBase,
                                               const uint32_t (&lengths)[MAX_ROUTES], uint32_t &unionCount)
    {
        auto input = pairInBuf.Get<float>();
        auto workspace = pairOutBuf.Get<float>();
        auto keys = workspace.ReinterpretCast<int32_t>();
        auto uniqueSources = unionSourceBuf.Get<int32_t>();
        const uint32_t sourceMask = SourceMaskForLength(actual);
        const int32_t keyBase = MissKeyDecodeBase(sourceMask);
        const uint32_t quota = GENERAL_SORT_CAPACITY / (routes * GENERAL_ROUTE_ALIGN) * GENERAL_ROUTE_ALIGN;
        uint32_t cursors[MAX_ROUTES] = {};
        uint32_t limits[MAX_ROUTES] = {};
        uint32_t offsets[MAX_ROUTES] = {};
        int32_t lastSource = -1;
        unionCount = 0U;
        for (uint32_t route = 0U; route < routes; ++route) {
            if (lengths[route] == 0U) {
                continue;
            }
            const uint64_t base = uint64_t(queryStart + route) * TOPK;
            const int32_t first = topkSourcesGm.GetValue(base);
            const int32_t last = topkSourcesGm.GetValue(base + lengths[route] - 1U);
            if (first < 0 || last < first || static_cast<uint32_t>(last) >= actual) {
                return false;
            }
        }
        while (true) {
            uint32_t padded = 0U;
            for (uint32_t route = 0U; route < routes; ++route) {
                const uint32_t remaining = lengths[route] - cursors[route];
                padded += (remaining + GENERAL_ROUTE_ALIGN - 1U) / GENERAL_ROUTE_ALIGN * GENERAL_ROUTE_ALIGN;
                limits[route] = lengths[route];
            }
            if (padded == 0U) {
                return true;
            }
            if (padded > GENERAL_SORT_CAPACITY) {
                // Take a common source-ID prefix across the already sorted
                // routes. At most quota entries per route enter this batch.
                // Later batches cannot contain a smaller source ID.
                int32_t cutoff = INT32_MAX;
                for (uint32_t route = 0U; route < routes; ++route) {
                    if (limits[route] - cursors[route] > quota) {
                        limits[route] = cursors[route] + quota;
                        const uint64_t base = uint64_t(queryStart + route) * TOPK;
                        const int32_t boundary = topkSourcesGm.GetValue(base + limits[route] - 1U);
                        cutoff = boundary < cutoff ? boundary : cutoff;
                    }
                }
                for (uint32_t route = 0U; route < routes; ++route) {
                    const uint64_t base = uint64_t(queryStart + route) * TOPK;
                    uint32_t low = cursors[route];
                    uint32_t high = limits[route];
                    while (low < high) {
                        const uint32_t mid = (low + high) >> 1U;
                        if (topkSourcesGm.GetValue(base + mid) <= cutoff) {
                            low = mid + 1U;
                        } else {
                            high = mid;
                        }
                    }
                    limits[route] = low;
                }
            }
            uint32_t total = 0U;
            uint32_t storage = 0U;
            for (uint32_t route = 0U; route < routes; ++route) {
                const uint32_t count = limits[route] - cursors[route];
                offsets[route] = storage;
                total += count;
                storage += (count + GENERAL_ROUTE_ALIGN - 1U) / GENERAL_ROUTE_ALIGN * GENERAL_ROUTE_ALIGN;
            }
            if (total == 0U || storage > GENERAL_SORT_CAPACITY) {
                return false;
            }
            const uint32_t sortLength = MissSortLength(storage);
            Duplicate(keys, 0, 2U * sortLength);
            Sync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            for (uint32_t route = 0U; route < routes; ++route) {
                const uint32_t count = limits[route] - cursors[route];
                if (count != 0U) {
                    const uint64_t base = uint64_t(queryStart + route) * TOPK + cursors[route];
                    const uint8_t pad = (GENERAL_ROUTE_ALIGN - count % GENERAL_ROUTE_ALIGN) % GENERAL_ROUTE_ALIGN;
                    DataCopyPad(keys[offsets[route]], topkSourcesGm[base],
                                AscendC::DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0},
                                AscendC::DataCopyPadExtParams<int32_t>{true, 0, pad, 0});
                }
            }
            Sync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            for (uint32_t route = 0U; route < routes; ++route) {
                const uint32_t count = limits[route] - cursors[route];
                if (count != 0U) {
                    auto routeKeys = keys[offsets[route]];
                    Muls(routeKeys, routeKeys, -1, count);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t route = 0U; route < routes; ++route) {
                const uint32_t count = limits[route] - cursors[route];
                if (count != 0U) {
                    auto routeKeys = keys[offsets[route]];
                    Adds(routeKeys, routeKeys, keyBase, count);
                }
                cursors[route] = limits[route];
            }
            PipeBarrier<PIPE_V>();
            LIMtpC8ServiceVec::SortAll(workspace, input, sortLength);
            PipeBarrier<PIPE_V>();
            const uint32_t unique = DeduplicateMergedMisses(workspace, input, total, uniqueSources,
                                                            occurrenceBuf.Get<uint32_t>(), false, sourceMask);
            // A source shared by several routes can straddle a batch boundary.
            const uint32_t skip = uniqueSources.GetValue(0) == lastSource ? 1U : 0U;
            const uint32_t count = unique - skip;
            if (count > cacheCount - unionCount) {
                return false;
            }
            if (count != 0U) {
                // Preserve alignment when a duplicate overlaps the last entry.
                const uint32_t offset = unionCount - skip;
                const uint16_t bytes = static_cast<uint16_t>(unique * sizeof(int32_t));
                Sync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(missSourcesGm[missBase + offset], uniqueSources, {1, bytes, 0, 0});
                Sync<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                unionCount += count;
                lastSource = uniqueSources.GetValue(unique - 1U);
            }
        }
    }

    __aicore__ inline void RefillMixedSteadyTopk(uint32_t queryStart, uint32_t routes, uint64_t missBase,
                                                const uint32_t *lengths, uint32_t unionCount, bool localMisses)
    {
        if (unionCount == 0U) {
            return;
        }
        auto unionSources = LocalMixedMissSources();
        auto unionSlots = LocalMixedMissSlots();
        // Join sorted route prefixes against the published union, as on the
        // continuous path. Keep one UB window for unions larger than CAPACITY.
        auto row = pairOutBuf.Get<float>().ReinterpretCast<int32_t>();
        uint32_t window = localMisses ? 0U : UINT32_MAX;
        uint32_t windowEnd = localMisses ? unionCount : 0U;
        for (uint32_t route = 0U; route < routes; ++route) {
            const uint32_t count = lengths[route];
            if (count == 0U) {
                continue;
            }
            const uint64_t topkBase = uint64_t(queryStart + route) * TOPK;
            const uint16_t bytes = static_cast<uint16_t>(count * sizeof(int32_t));
            Sync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(row, topkSourcesGm[topkBase], {1, bytes, 0, 0}, {false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            uint32_t cursor = 0U;
            if (unionCount > CAPACITY) {
                // Skip windows before this route's first miss.
                const int32_t first = row.GetValue(0U);
                uint32_t high = unionCount;
                while (cursor < high) {
                    const uint32_t mid = cursor + (high - cursor) / 2U;
                    if (missSourcesGm.GetValue(missBase + mid) < first) {
                        cursor = mid + 1U;
                    } else {
                        high = mid;
                    }
                }
            }
            for (uint32_t position = 0U; position < count; ++position) {
                const int32_t source = row.GetValue(position);
                int32_t slot = -1;
                while (cursor < unionCount) {
                    if (cursor < window || cursor >= windowEnd) {
                        window = cursor / CAPACITY * CAPACITY;
                        windowEnd = LIMtpC8Common::Min(window + CAPACITY, unionCount);
                        const uint16_t windowBytes = static_cast<uint16_t>((windowEnd - window) * sizeof(int32_t));
                        Sync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                        DataCopyPad(unionSources, missSourcesGm[missBase + window],
                                    {1, windowBytes, 0, 0}, {false, 0, 0, 0});
                        DataCopyPad(unionSlots, missDestinationsGm[missBase + window],
                                    {1, windowBytes, 0, 0}, {false, 0, 0, 0});
                        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                    }
                    const int32_t candidate = unionSources.GetValue(cursor - window);
                    if (candidate >= source) {
                        if (candidate == source) {
                            slot = unionSlots.GetValue(cursor - window);
                        }
                        break;
                    }
                    ++cursor;
                }
                row.SetValue(position, slot);
            }
            Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(topkDestinationsGm[topkBase], row, {1, bytes, 0, 0});
            Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
    }

    __aicore__ inline void PublishMixedLocalOutputs(uint32_t queryStart, uint32_t routes, uint64_t missBase,
                                                    const uint32_t *lengths, uint32_t occurrences,
                                                    uint32_t committed, bool captureOccurrences)
    {
        if (committed == 0U) {
            return;
        }
        auto rows = pairOutBuf.Get<float>();
        if (captureOccurrences) {
            PrepareTopkRows(occurrences, committed, occurrenceBuf.Get<uint32_t>(), LocalMixedMissSlots(), rows);
        }
        const uint16_t bytes = static_cast<uint16_t>(committed * sizeof(int32_t));
        Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(missSourcesGm[missBase], LocalMixedMissSources(), {1, bytes, 0, 0});
        DataCopyPad(missDestinationsGm[missBase], LocalMixedMissSlots(), {1, bytes, 0, 0});
        auto destinations = rows.ReinterpretCast<int32_t>();
        for (uint32_t route = 0U; captureOccurrences && route < routes; ++route) {
            if (lengths[route] != 0U) {
                DataCopyPad(topkDestinationsGm[uint64_t(queryStart + route) * TOPK], destinations[route * TOPK],
                            {1, static_cast<uint16_t>(lengths[route] * sizeof(int32_t)), 0, 0});
            }
        }
        Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline bool UpdateMixedCache(uint32_t batch, uint32_t queryStart, uint32_t queryEnd,
                                            bool firstFill)
    {
        if (queryStart >= queryEnd || queryEnd > tSize || queryEnd - queryStart > MAX_ROUTES) {
            return false;
        }
        const uint32_t routes = queryEnd - queryStart;
        const uint32_t actual = actualSeqLengthsKeyGm.GetValue(batch);
        const uint32_t cacheCount = cacheTokensGm.GetValue(batch);
        const auto row = static_cast<uint32_t>(reqEntriesGm.GetValue(batch));
        const uint64_t cacheBase = uint64_t(row) * sourceCapacity;
        const uint64_t bitmapBase = uint64_t(batch) * bitmapStride;
        bitmapWindow = UINT32_MAX;
        const uint64_t missBase = uint64_t(batch) * MISS_CAPACITY;
        uint32_t occurrences = 0U;
        uint32_t lengths[MAX_ROUTES] = {};
        for (uint32_t route = queryStart; route < queryEnd; ++route) {
            const auto count = static_cast<uint32_t>(routeMissCountsGm.GetValue(uint64_t(route) * ROUTE_COUNT_STRIDE));
            if (count > TOPK) {
                return false;
            }
            lengths[route - queryStart] = count;
            occurrences += count;
        }
        if (static_cast<uint32_t>(candidateLengthsGm.GetValue(batch)) < cacheCount) {
            // Every offloaded token fits. Skip the query union and publish bitmap runs in order.
            const uint32_t length = static_cast<uint32_t>(candidateLengthsGm.GetValue(batch));
            uint32_t cached = 0U;
            if (firstFill) {
                ClearFirstDecodePool(row);
            } else if (!lim_incremental::CountCached(offloadBitmapGm[bitmapBase], cacheSlotsGm[cacheBase],
                                                     kvBlockShift, length, actual, cached)) {
                return false;
            }
            const uint32_t copies = length - cached;
            if (occurrences > 0U && copies == 0U) return false;
            if (copies == 0U) {
                PublishCounts(batch, queryStart, queryEnd, 0, 0);
                return true;
            }
            // Keep Arange's seed separate from the slice being read by MTE3.
            auto identity = pairInBuf.Get<int32_t>();
            auto ids = identity[FIRST_DECODE_LIST_CHUNK];
            Arange<int32_t>(identity, 0, 1, static_cast<int32_t>(FIRST_DECODE_LIST_CHUNK));
            PipeBarrier<PIPE_V>();
            const uint32_t page = 1U << kvBlockShift;
            uint32_t written = 0U;
            for (uint32_t end = 0U; end < actual && written < copies;) {
                uint32_t start = NextOffloadedRun(bitmapBase, actual, end);
                while (start < end) {
                    if (!firstFill && cacheSlotsGm.GetValue(cacheBase + start) >= 0) {
                        start += page;
                        continue;
                    }
                    const uint32_t limit = LIMtpC8Common::Min(end, start + FIRST_DECODE_LIST_CHUNK);
                    uint32_t stop = firstFill ? limit : start + page;
                    while (stop < limit && cacheSlotsGm.GetValue(cacheBase + stop) < 0) stop += page;
                    const uint32_t count = stop - start;
                    if (count > copies - written) return false;
                    Adds(ids, identity, static_cast<int32_t>(start), count);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    DataCopyPad(missSourcesGm[missBase + written], ids,
                                {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0});
                    for (uint32_t i = 0U; i < count; ++i) {
                        cacheSlotsGm.SetValue(cacheBase + start + i, static_cast<int32_t>(cached + written + i));
                    }
                    Sync<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                    written += count;
                    start = stop;
                }
            }
            if (written != copies) return false;
            PublishFirstDecodeLists(batch, copies, ids, true, cached);
            ResolveFirstDecodeTopk(queryStart, queryEnd, 0U, ids, row, true);
            PublishCounts(batch, queryStart, queryEnd, copies, ROUTE_COUNTS_FROM_WORKSPACE);
            return true;
        }
        if (occurrences == 0U && !firstFill) {
            PublishCounts(batch, queryStart, queryEnd, 0, 0);
            return true;
        }

        auto input = pairInBuf.Get<float>();
        auto routeSources = input.ReinterpretCast<int32_t>();
        auto sources = unionSourceBuf.Get<int32_t>();
        uint32_t unionCount = 0U;
        bool localMisses = !firstFill;
        const bool captureOccurrences = !firstFill && routes <= LOCAL_MAX_ROUTES &&
            UseCompactOccurrenceMap(occurrences);
        if (routes <= ROUTES && occurrences != 0U) {
            auto merged = pairOutBuf.Get<float>();
            MergeMissPairs(batch, lengths, input, merged);
            unionCount = DeduplicateMergedMisses(merged, input, occurrences, sources,
                                                 occurrenceBuf.Get<uint32_t>(), captureOccurrences,
                                                 SourceMaskForLength(actual));
        } else if (routes > ROUTES && firstFill) {
            if (!BuildMixedFirstFillUnion(queryStart, routes, actual, cacheCount, missBase, lengths, unionCount)) {
                return false;
            }
        } else if (!firstFill) {
            const auto result = BuildLocalWideMissUnion(queryStart, routes, lengths, occurrences,
                                                        SourceMaskForLength(actual), 0, actual,
                                                        captureOccurrences, unionCount);
            if (result == WideMissUnionResult::Invalid) {
                return false;
            }
            if (result == WideMissUnionResult::Overflow) {
                localMisses = false;
                if (!MergeWideMissPrefixes<false>(queryStart, routes, lengths, nullptr, missBase,
                                                  cacheCount, sources, unionCount)) {
                    return false;
                }
            }
        }

        if (unionCount > cacheCount) {
            return false;
        }
        if (localMisses) {
            Sync<HardEvent::S_V>(HardEvent::S_V);
            const uint32_t aligned = (unionCount + GENERAL_ROUTE_ALIGN - 1U) /
                GENERAL_ROUTE_ALIGN * GENERAL_ROUTE_ALIGN;
            DataCopy(LocalMixedMissSources(), sources, aligned);
            Sync<HardEvent::V_S>(HardEvent::V_S);
        } else if (firstFill && routes <= ROUTES && unionCount != 0U) {
            Sync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Sync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(missSourcesGm[missBase], sources,
                        {1, static_cast<uint16_t>(unionCount * sizeof(int32_t)), 0, 0});
            Sync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }

        if (!ValidateMixedMissSources(bitmapBase, missBase, actual, unionCount, localMisses)) {
            return false;
        }

        uint32_t committed = 0U;
        if (firstFill) {
            if (!AppendFillSources(missBase, actual, cacheCount, unionCount, bitmapBase, true)) {
                return false;
            }
            ClearFirstDecodePool(row);
            for (uint32_t i = 0U; i < cacheCount; ++i) {
                const auto source = static_cast<uint32_t>(missSourcesGm.GetValue(missBase + i));
                cacheSlotsGm.SetValue(cacheBase + source, static_cast<int32_t>(i));
            }
            PublishFirstDecodeLists(batch, cacheCount, routeSources, true);
            committed = cacheCount;
        } else {
            committed = FindAndApplyMixedVictims(bitmapBase, missBase, row, actual, cacheCount,
                                                  unionCount, queryStart, routes, localMisses);
        }
        if (localMisses) {
            if (!captureOccurrences) {
                RefillMixedSteadyTopk(queryStart, routes, missBase, lengths, committed, true);
            }
            PublishMixedLocalOutputs(queryStart, routes, missBase, lengths, occurrences, committed, captureOccurrences);
        } else if (firstFill || committed == unionCount) {
            auto unionSources = pairOutBuf.Get<float>().ReinterpretCast<int32_t>();
            ResolveFirstDecodeTopk(queryStart, queryEnd, unionCount, unionSources, row, true);
        } else {
            RefillMixedSteadyTopk(queryStart, routes, missBase, lengths, committed, false);
        }
        PublishCounts(batch, queryStart, queryEnd, committed, ROUTE_COUNTS_FROM_WORKSPACE);
        return true;
    }

    __aicore__ inline void ProcessBatch(uint32_t batch)
    {
        const uint32_t queryStart = batch == 0U ? 0U :
            static_cast<uint32_t>(actualSeqLengthsQueryGm.GetValue(batch - 1U));
        const uint32_t queryEnd =
            static_cast<uint32_t>(actualSeqLengthsQueryGm.GetValue(batch));
        const int32_t state = requestStateGm.GetValue(batch);
        offloadStart = (state == HisparseLIMQuantConfig::REQUEST_STATE_FIRST_DECODE ||
                        state == HisparseLIMQuantConfig::REQUEST_STATE_STEADY)
            ? offloadStartsGm.GetValue(batch) : 0U;
        if (state == HisparseLIMQuantConfig::REQUEST_STATE_NON_OFFLOAD) {
            const int32_t actual = actualSeqLengthsKeyGm.GetValue(batch);
            const int32_t row = reqEntriesGm.GetValue(batch);
            if (queryStart >= queryEnd || queryEnd > tSize ||
                (batch + 1U == batchSize && queryEnd != tSize) ||
                queryEnd - queryStart > MAX_ROUTES ||
                actual < static_cast<int32_t>(queryEnd - queryStart) ||
                actual > static_cast<int32_t>(sourceCapacity) ||
                row < 0 || static_cast<uint32_t>(row) >= poolSize) {
                PublishSafeFailure(batch, queryStart, queryEnd);
                return;
            }
            // Standard LI already writes source IDs to both TopK outputs.
            // Avoid a second GM -> UB -> GM copy of every 2048-entry route.
            PublishCounts(batch, queryStart, queryEnd, 0, 0);
            return;
        }
        if (state == HisparseLIMQuantConfig::REQUEST_STATE_FIRST_DECODE) {
            InitializeFirstDecode(batch);
            return;
        }
        if (state == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_FIRST_FILL ||
            state == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY) {
            if (!UpdateMixedCache(batch, queryStart, queryEnd, state == HisparseLIMQuantConfig::REQUEST_STATE_MIXED_FIRST_FILL)) {
                PublishSafeFailure(batch, queryStart, queryEnd);
            }
            return;
        }
        if (state != HisparseLIMQuantConfig::REQUEST_STATE_STEADY) {
            PublishSafeFailure(batch, queryStart, queryEnd);
            return;
        }
        // Preserve the stable optimized MTP3 implementation when its score
        // and route workspace layout is identical to the legacy branch.
        if (queryEnd - queryStart != ROUTES || queryStart != batch * ROUTES) {
            ProcessGeneralizedSteady(batch, queryStart, queryEnd);
            return;
        }
        int32_t validatedRow = -1;
        uint32_t validatedEnd = 0U;
        uint32_t validatedCache = 0U;
        if (!ValidateOffloadRequest(batch, queryStart, queryEnd, validatedRow,
                                    validatedEnd, validatedCache)) {
            PublishSafeFailure(batch, queryStart, queryEnd);
            return;
        }
        const uint32_t sourceMask = SourceMaskForLength(actualSeqLengthsKeyGm.GetValue(batch));
        LocalTensor<float> input = pairInBuf.Get<float>();
        LocalTensor<float> merged = pairOutBuf.Get<float>();
        // The eviction merge temporary extends beyond input's lower half, so
        // union sources use a dedicated 32-KiB UB buffer.  The accumulator
        // only uses merged's lower half; its upper half safely holds union
        // destinations across eviction and final TopK patching.
        LocalTensor<int32_t> unionSources = unionSourceBuf.Get<int32_t>();
        LocalTensor<int32_t> unionDestinations =
            merged.ReinterpretCast<int32_t>()[CAPACITY];
        LocalTensor<uint32_t> occurrences = occurrenceBuf.Get<uint32_t>();
        LocalTensor<int32_t> countLocal = occurrences.ReinterpretCast<int32_t>();
        const uint64_t countBase =
            static_cast<uint64_t>(batch) * ROUTES * ROUTE_COUNT_STRIDE;
        DataCopy(countLocal, routeMissCountsGm[countBase],
                 ROUTES * ROUTE_COUNT_STRIDE);
        Sync<HardEvent::MTE2_S>(HardEvent::MTE2_S);

        uint32_t lengths[ROUTES] = {0U, 0U, 0U, 0U};
        for (uint32_t route = 0U; route < ROUTES; ++route) {
            const int32_t value =
                countLocal.GetValue(route * ROUTE_COUNT_STRIDE);
            lengths[route] = value > 0 && value <= static_cast<int32_t>(TOPK)
                                 ? static_cast<uint32_t>(value)
                                 : 0U;
        }

        const uint32_t total = lengths[0] + lengths[1] + lengths[2] + lengths[3];
        if (total == 0U) {
            PublishFinalOutputs(batch, lengths, 0U, countLocal, unionSources,
                                unionDestinations, merged);
            return;
        }

        MergeMissPairs(batch, lengths, input, merged);

        const bool captureOccurrences = UseCompactOccurrenceMap(total);
        const uint32_t count = DeduplicateMergedMisses(
            merged, input, total, unionSources, occurrences,
            captureOccurrences, sourceMask);

        const uint32_t updated = FindEvictSlotsAndUpdateCache(
            batch, validatedEnd, validatedCache,
            static_cast<uint32_t>(validatedRow), count, lengths, input,
            merged, unionSources, unionDestinations);
        if (captureOccurrences) {
            PrepareTopkRows(total, updated, occurrences, unionDestinations,
                            merged);
        } else {
            PrepareTopkRowsFallback(batch, lengths, updated, unionSources,
                                    unionDestinations, input, merged);
        }
        PublishFinalOutputs(batch, lengths, updated, countLocal,
                            unionSources, unionDestinations, merged);
    }

    GlobalTensor<float> pair0Gm;
    GlobalTensor<float> pair1Gm;
    GlobalTensor<int32_t> candidateLengthsGm;
    GlobalTensor<int32_t> actualSeqLengthsQueryGm;
    GlobalTensor<int32_t> actualSeqLengthsKeyGm;
    GlobalTensor<int32_t> requestStateGm;
    GlobalTensor<uint32_t> offloadBitmapGm;
    GlobalTensor<uint32_t> offloadStartsGm;
    GlobalTensor<int32_t> cacheSlotsGm;
    GlobalTensor<int32_t> cacheTokensGm;
    GlobalTensor<int32_t> reqEntriesGm;
    GlobalTensor<float> scoreScratchGm;
    GlobalTensor<float> thresholdScratchGm;
    GlobalTensor<int32_t> routeMissCountsGm;
    GlobalTensor<int32_t> missSourcesGm;
    GlobalTensor<int32_t> missDestinationsGm;
    GlobalTensor<int32_t> countsGm;
    GlobalTensor<int32_t> topkSourcesGm;
    GlobalTensor<int32_t> topkDestinationsGm;
    GlobalTensor<int32_t> topkMissCountsGm;
    TBuf<TPosition::VECCALC> pairInBuf;
    TBuf<TPosition::VECCALC> pairOutBuf;
    TBuf<TPosition::VECCALC> unionSourceBuf;
    TBuf<TPosition::VECCALC> occurrenceBuf;
    uint32_t batchSize = 0U;
    uint32_t tSize = 0U;
    uint32_t scoreStride = 0U;
    uint32_t sourceCapacity = 0U;
    uint32_t poolSize = 0U;
    uint32_t bitmapStride = 0U;
    uint32_t bitmapWindow = UINT32_MAX;
    uint32_t offloadStart = 0U;
    uint32_t kvBlockShift = 0U;
};
} // namespace MtpC8Union

#endif
