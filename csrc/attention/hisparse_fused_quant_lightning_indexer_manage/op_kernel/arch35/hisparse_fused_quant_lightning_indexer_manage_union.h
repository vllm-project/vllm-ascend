/**
 * A5 C8 Stage 2-4 ordered union from vLLM-ascend-DSA li_manage_c8.
 * Adaptations are limited to the standardized ABI/lifecycle: no pool status
 * column, budget from num_cache_tokens, 32768-wide miss output, and compact
 * caller-owned counts staged to avoid cross-request false sharing.
 */

#ifndef HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_UNION_H
#define HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_UNION_H

#include "../lim_incremental.h"
#include "kernel_operator.h"
#include "hisparse_fused_quant_lightning_indexer_manage_union_vf.h"
#include "hisparse_fused_quant_lightning_indexer_manage_sort.h"
#include "arch35_payload_c8/payload/hist_topk_index_update_a5_topk.h"
#include "hisparse_fused_quant_lightning_indexer_manage_workspace.h"
#include "lim_request_contract.h"
#include "lim_simt_postprocess.h"
#include "lim_simt_wide_postprocess.h"
#include "lim_pool_contract.h"
#include "lim_payload_layout.h"
#include "lim_cache_budget.h"
#include "lim_first_fill.h"
#include "arch35_payload_c8/payload/lim_normalize_pool_slots_vf.h"

namespace fused_quant_li_manage {
using namespace AscendC;

constexpr uint32_t UNION_ROUTES = 4U;
constexpr uint32_t UNION_MAX_ROUTES = lim_request_limits::MAX_ROUTES;
constexpr uint32_t UNION_TOPK = lim_request_limits::TOPK;
constexpr int32_t UNION_ROW_MODE_SPARSE = lim_request_limits::STEADY_STATE;
constexpr uint32_t UNION_CAPACITY = UNION_ROUTES * UNION_TOPK;
constexpr uint32_t UNION_PAIR_WORDS = UNION_TOPK * 2U;
// Match A3's generalized union: fixed-bucket SortAll up to 4096
// occurrences, then an ordered k-way union over the original route rows.
constexpr uint32_t UNION_SMALL_MISS_OCCURRENCES =
    fused_quant_li_manage_sort::CAPACITY;
static_assert(2U * UNION_SMALL_MISS_OCCURRENCES <= UNION_CAPACITY * 2U,
              "SortAll input and scratch must fit the pair buffers");
constexpr uint32_t RANK_ALIGNMENT = 256U;
constexpr uint32_t RANK_BINS = 256U;
constexpr uint32_t RANK_SLOTS = (lim_cache_budget::MAX_CACHE_TOKENS + RANK_ALIGNMENT - 1U) /
    RANK_ALIGNMENT * RANK_ALIGNMENT;
constexpr uint8_t RANK_VACANT = 0xffU;
constexpr uint8_t RANK_PROTECTED = 0xfeU;
constexpr uint32_t RANK_SHARD_SLOTS = RANK_SLOTS;
constexpr uint32_t RANK_SHARD_IMPORT_TILE = 4096U;
constexpr uint32_t RANK_WHOLE_IMPORT_SLOTS = 16384U;
constexpr uint32_t RANK_SHARD_ROW_BYTES = RANK_SHARD_SLOTS * (2U * sizeof(uint16_t) + sizeof(uint8_t));
constexpr uint32_t RANK_SHARED_ROW_BYTES = RANK_SLOTS * 2U * sizeof(uint32_t);
static_assert(RANK_SHARD_IMPORT_TILE * 5U <=
                  UNION_CAPACITY * sizeof(uint16_t) + 4U * RANK_BINS * sizeof(uint32_t),
              "one import chunk must fit selection and histogram scratch");
static_assert(((lim_payload_layout::MAX_SOURCE_CAPACITY - 1U) >> 16U) < RANK_PROTECTED,
              "source high byte must not overlap rank sentinels");
constexpr uint32_t RANK_SCRATCH_BYTES = RANK_SLOTS +
    UNION_CAPACITY * sizeof(uint16_t) + 4U * RANK_BINS * sizeof(uint32_t);
static_assert(RANK_SLOTS * sizeof(uint16_t) <= UNION_CAPACITY * 2U * sizeof(int32_t),
              "one slot table must fit in a pair buffer");
static_assert(UNION_CAPACITY * 5U * sizeof(int32_t) + 5U * 32U +
    RANK_SCRATCH_BYTES <= LIM_SIMT_USER_UB_BYTES, "rank buffers exceed management UB");

template <HardEvent event>
__aicore__ inline void UnionSync(HardEvent value)
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(value));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

class OrderedMissUnion {
public:
    __aicore__ inline void Init(
        GM_ADDR routePairs, GM_ADDR routeCounts,
        GM_ADDR scoreWorkspace, GM_ADDR actualSeqLengthsQuery,
        GM_ADDR offloadedLens, GM_ADDR offloadStarts,
        GM_ADDR finalSeqLengthsKv, GM_ADDR rowModes, GM_ADDR mixedModes, GM_ADDR bitmap,
        GM_ADDR reqPoolEntries, GM_ADDR cacheSlots, GM_ADDR numCacheTokens,
        GM_ADDR unionSources, GM_ADDR unionDestinations,
        GM_ADDR unionCounts, GM_ADDR topkSlots, GM_ADDR topkIndex,
        GM_ADDR perQueryMissCounts,
        GM_ADDR requestStatus, GM_ADDR routeStatus,
        uint32_t tokenCapacity, uint32_t outputCapacity,
        uint32_t scoreRowStride, uint32_t batchSize,
        uint32_t poolSize, uint32_t totalQueryRows,
        uint32_t maxCandidateLen, bool allowOrderedFirstFill,
        const HisparseFusedQuantLightningIndexerManageTilingData *tiling,
        TPipe *pipe)
    {
        routePairsGm_.SetGlobalBuffer((__gm__ int32_t *)routePairs);
        routeCountsGm_.SetGlobalBuffer((__gm__ int32_t *)routeCounts);
        scoreWorkspaceGm_.SetGlobalBuffer((__gm__ uint16_t *)scoreWorkspace);
        actualSeqLengthsQueryGm_.SetGlobalBuffer(
            (__gm__ int32_t *)actualSeqLengthsQuery);
        offloadedLensGm_.SetGlobalBuffer((__gm__ int32_t *)offloadedLens);
        offloadStartsGm_.SetGlobalBuffer((__gm__ int32_t *)offloadStarts);
        finalSeqLengthsKvGm_.SetGlobalBuffer(
            (__gm__ int32_t *)finalSeqLengthsKv);
        rowModesGm_.SetGlobalBuffer((__gm__ int32_t *)rowModes);
        mixedModesGm_.SetGlobalBuffer((__gm__ int32_t *)mixedModes);
        offloadBitmapGm_.SetGlobalBuffer((__gm__ uint32_t *)bitmap);
        kvBlockShift_ = 63U - ScalarCountLeadingZero(static_cast<uint64_t>(tiling->kvBlockSize));
        reqPoolEntriesGm_.SetGlobalBuffer((__gm__ int32_t *)reqPoolEntries);
        cacheSlotsGm_.SetGlobalBuffer((__gm__ int32_t *)cacheSlots);
        numCacheTokensGm_.SetGlobalBuffer((__gm__ int32_t *)numCacheTokens);
        unionSourcesGm_.SetGlobalBuffer((__gm__ int32_t *)unionSources);
        unionDestinationsGm_.SetGlobalBuffer(
            (__gm__ int32_t *)unionDestinations);
        unionCountsGm_.SetGlobalBuffer((__gm__ int32_t *)unionCounts);
        topkSlotsGm_.SetGlobalBuffer(
            (__gm__ int32_t *)topkSlots);
        topkIndexGm_.SetGlobalBuffer(
            (__gm__ int32_t *)topkIndex);
        perQueryMissCountsGm_.SetGlobalBuffer(
            (__gm__ int32_t *)perQueryMissCounts);
        requestStatusGm_.SetGlobalBuffer((__gm__ int32_t *)requestStatus);
        routeStatusGm_.SetGlobalBuffer((__gm__ int32_t *)routeStatus);
        sourceCapacity_ = tokenCapacity;
        poolStride_ = tokenCapacity;
        outputCapacity_ = outputCapacity;
        scoreRowStride_ = scoreRowStride;
        batchSize_ = batchSize;
        poolSize_ = poolSize;
        totalQueryRows_ = totalQueryRows;
        maxCandidateLen_ = maxCandidateLen;
        allowOrderedFirstFill_ = allowOrderedFirstFill;
        tiling_ = tiling;
        metadata_.Init(actualSeqLengthsQuery, finalSeqLengthsKv,
                       offloadedLens, numCacheTokens, rowModes,
                       reqPoolEntries, tiling);
        pipe->InitBuffer(pairInputBuf_,
                         UNION_CAPACITY * 2U * sizeof(float));
        pipe->InitBuffer(pairOutputBuf_,
                         UNION_CAPACITY * 2U * sizeof(float));
        pipe->InitBuffer(sourceBuf_,
                         UNION_CAPACITY * sizeof(int32_t));
        // Four independent route-status rows plus one request-status row
        // avoid compact-output false sharing across request owners.
        pipe->InitBuffer(countBuf_, 5U * 32U);
        pipe->InitBuffer(rankBuf_, RANK_SCRATCH_BYTES);
    }

    __aicore__ inline void Process(uint32_t first, uint32_t stride)
    {
        for (uint32_t batch = first; batch < batchSize_; batch += stride) {
            ProcessRequest(batch);
        }
    }

    // The standardized compact count tensors can share a physical write
    // granule across requests. Stage each owner's counts in disjoint 32-byte
    // rows, then let one core publish the compact public tensors.
    __aicore__ inline void PublishCounts(bool allContinuousSteady)
    {
#if LIM_SIMT_POSTPROCESS
        if (allContinuousSteady && batchSize_ > 1U) {
            asc_vf_call<lim_simt::PublishRankedCounts>(dim3(LIM_SIMT_THREADS),
                (__gm__ int32_t *)routeStatusGm_.GetPhyAddr(), (__gm__ int32_t *)requestStatusGm_.GetPhyAddr(),
                (__gm__ int32_t *)perQueryMissCountsGm_.GetPhyAddr(), (__gm__ int32_t *)unionCountsGm_.GetPhyAddr(),
                totalQueryRows_, batchSize_);
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
            return;
        }
#else
        (void)allContinuousSteady;
#endif
        uint32_t queryEnd = 0U;
        for (uint32_t batch = 0U; batch < batchSize_; ++batch) {
            // The kernel entry validated monotonic query ends.
            const uint32_t queryStart = queryEnd;
            queryEnd = static_cast<uint32_t>(actualSeqLengthsQueryGm_.GetValue(batch));
            const int32_t state = rowModesGm_.GetValue(batch);
            if (state != UNION_ROW_MODE_SPARSE && !OwnsContinuousFirstFill(batch, state) &&
                mixedModesGm_.GetValue(batch) == 0)
                continue;
            for (uint32_t route = queryStart; route < queryEnd; ++route)
                perQueryMissCountsGm_.SetValue(
                    route, routeStatusGm_.GetValue(route * 8U));
            if (batchSize_ != 1U)
                unionCountsGm_.SetValue(
                    batch, requestStatusGm_.GetValue(batch * 8U));
        }
    }

private:
    __aicore__ inline bool OwnsContinuousFirstFill(uint32_t batch, int32_t state) const
    {
        return allowOrderedFirstFill_ && state == lim_request_limits::FIRST_FILL_STATE &&
            metadata_.UsesOrderedFirstFill(batch);
    }

    struct SparseRequestMetadata {
        uint32_t offloadStart;
        uint32_t offloadEnd;
        uint32_t poolRow;
        uint32_t budget;
    };

    struct RankedSteady {
        SparseRequestMetadata metadata;
        uint32_t lengths[UNION_MAX_ROUTES];
        uint32_t count;
        bool incomingResident;
    };

    __aicore__ inline uint32_t Deduplicate(
        LocalTensor<float> merged, uint32_t total,
        LocalTensor<int32_t> output)
    {
        FusedQuantLiManageUnionVF::DeduplicateSortedPairs(
            (__ubuf__ uint32_t *)output.GetPhyAddr(),
            (__ubuf__ uint32_t *)merged.GetPhyAddr(), total);
        const uint32_t count = static_cast<uint32_t>(
            GetSpr<SpecialPurposeReg::AR>() / sizeof(uint32_t));
        PipeBarrier<PIPE_V>();
        // The following victim phase reuses the merged-pair UB allocation.
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        return count;
    }

    __aicore__ inline uint32_t ReadBudget(
        uint32_t batch, uint32_t poolRow)
    {
        (void)poolRow;
        return static_cast<uint32_t>(numCacheTokensGm_.GetValue(batch));
    }

    __aicore__ inline uint64_t WorkspaceRouteRow(
        uint32_t batch, uint32_t queryStart, uint32_t route) const
    {
        return tiling_->compactRouteRows != 0U
            ? static_cast<uint64_t>(queryStart) + route
            : static_cast<uint64_t>(batch) * UNION_ROUTES + route;
    }

    __aicore__ inline bool QueryRange(
        uint32_t batch, uint32_t &queryStart,
        uint32_t &queryEnd, uint32_t &routeCount)
    {
        const int32_t end = actualSeqLengthsQueryGm_.GetValue(batch);
        const int32_t start = batch == 0U
            ? 0 : actualSeqLengthsQueryGm_.GetValue(batch - 1U);
        if (start < 0 || end <= start ||
            end > static_cast<int32_t>(totalQueryRows_) ||
            end - start > static_cast<int32_t>(UNION_MAX_ROUTES)) {
            return false;
        }
        queryStart = static_cast<uint32_t>(start);
        queryEnd = static_cast<uint32_t>(end);
        routeCount = queryEnd - queryStart;
        return true;
    }

#if LIM_SIMT_POSTPROCESS
    __aicore__ inline void LoadRankedTile(
        LocalTensor<uint16_t> bank, uint64_t poolBase, uint64_t scoreBase,
        uint32_t source, uint32_t length, uint32_t tile, uint32_t routes)
    {
        auto scores = bank[tile * 2U];
        DataCopyPad(bank.ReinterpretCast<int32_t>(), cacheSlotsGm_[poolBase + source],
            {1U, length * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
            {false, 0U, 0U, 0U});
        const uint32_t scoreBytes = length * sizeof(uint16_t);
        if (length == tile && routes > 1U) {
            DataCopyPad(scores, scoreWorkspaceGm_[scoreBase + source],
                {static_cast<uint16_t>(routes), scoreBytes,
                 (scoreRowStride_ - tile) * static_cast<uint32_t>(sizeof(uint16_t)), 0U, 0U},
                {false, 0U, 0U, 0U});
        } else {
            for (uint32_t route = 0U; route < routes; ++route) {
                DataCopyPad(scores[route * tile],
                    scoreWorkspaceGm_[scoreBase + static_cast<uint64_t>(route) * scoreRowStride_ + source],
                    {1U, scoreBytes, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
            }
        }
    }
#endif

    __aicore__ inline void InitializeRankedSlots(uint32_t queryStart, uint32_t routeCount,
                                               uint32_t budget, bool protectHits)
    {
        // The whole continuous interval is causally visible to every route.
        auto keys = pairInputBuf_.Get<uint16_t>();
        auto rankScratch = rankBuf_.Get<uint8_t>();
        auto sourceHigh = rankScratch;
        auto selected = rankScratch[RANK_SLOTS].ReinterpretCast<uint16_t>();
        auto hitSlots = selected.ReinterpretCast<int32_t>();
        const uint32_t width = (budget + RANK_ALIGNMENT - 1U) /
            RANK_ALIGNMENT * RANK_ALIGNMENT;
        Duplicate(keys, static_cast<uint16_t>(0), width);
        Duplicate(sourceHigh, RANK_VACANT, width);
        if (!protectHits) {
            Duplicate(pairOutputBuf_.Get<uint16_t>(), static_cast<uint16_t>(0), width);
            PipeBarrier<PIPE_V>();
            return;
        }
#if LIM_SIMT_POSTPROCESS
        PipeBarrier<PIPE_V>();
        constexpr uint32_t narrowHitRows = UNION_CAPACITY * sizeof(uint16_t) / (UNION_TOPK * sizeof(int32_t));
        constexpr uint32_t wideHitRows = UNION_CAPACITY * 2U / UNION_TOPK;
        const bool usePairBuffer = routeCount > narrowHitRows;
        const uint32_t hitRowsPerBatch = usePairBuffer ? wideHitRows : narrowHitRows;
        // The low Source ID table is not live until the scan starts.
        if (usePairBuffer) hitSlots = pairOutputBuf_.Get<int32_t>();
        for (uint32_t route = 0U; route < routeCount; route += hitRowsPerBatch) {
            const uint32_t remaining = routeCount - route;
            const uint32_t rows = remaining < hitRowsPerBatch ? remaining : hitRowsPerBatch;
            const uint64_t row = static_cast<uint64_t>(queryStart + route) * UNION_TOPK;
            DataCopy(hitSlots, topkSlotsGm_[row], rows * UNION_TOPK);
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            asc_vf_call<lim_simt::ProtectRankedHits>(
                dim3(LIM_SIMT_THREADS), (__ubuf__ int32_t *)hitSlots.GetPhyAddr(),
                (__ubuf__ uint8_t *)sourceHigh.GetPhyAddr(), UNION_TOPK, rows, budget, RANK_PROTECTED);
            UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        }
#else
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        for (uint32_t route = 0; route < routeCount; ++route) {
            const uint64_t row = static_cast<uint64_t>(queryStart + route) * UNION_TOPK;
            DataCopy(hitSlots, topkSlotsGm_[row], UNION_TOPK);
            UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (uint32_t i = 0; i < UNION_TOPK; ++i) {
                const uint32_t slot = static_cast<uint32_t>(hitSlots.GetValue(i));
                if (slot < budget) sourceHigh.SetValue(slot, RANK_PROTECTED);
            }
            UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        }
#endif
    }

    template <bool Shared = false, bool Mixed = false>
    __aicore__ inline void ScanRankedSlots(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        uint32_t offloadStart, uint32_t offloadEnd, uint32_t poolRow,
        uint32_t budget, uint32_t count, GM_ADDR records = nullptr,
        GM_ADDR offloadBitmap = nullptr, uint32_t firstVisible = 0U)
    {
        static_assert(!Shared || !Mixed, "mixed ranked requests use one owner");
        auto keys = pairInputBuf_.Get<uint16_t>();
        auto sourceLow = pairOutputBuf_.Get<uint16_t>();
        auto sourceHigh = rankBuf_.Get<uint8_t>();
        const uint64_t poolBase = static_cast<uint64_t>(poolRow) * poolStride_;
        const uint64_t scoreBase = WorkspaceRouteRow(batch, queryStart, 0U) * scoreRowStride_;
#if LIM_SIMT_POSTPROCESS
        // Shared scans write directly into one request table. Neither pair
        // buffer needs space reserved for the owner's by-slot data.
        const uint32_t width = Shared ? 0U :
            (budget + RANK_ALIGNMENT - 1U) / RANK_ALIGNMENT * RANK_ALIGNMENT;
        auto selected = sourceHigh[RANK_SLOTS].ReinterpretCast<uint16_t>();
        auto rank = sourceHigh[RANK_SLOTS + UNION_CAPACITY * sizeof(uint16_t)]
            .ReinterpretCast<uint32_t>();
        // During collection only the first width halfwords of each pair
        // buffer hold by-slot data. A small budget leaves room for two 32 KiB
        // DMA banks. For larger budgets, use the other existing scratch areas.
        constexpr uint32_t bankWords = UNION_CAPACITY / 2U;
        constexpr uint32_t pairHalfwords = UNION_CAPACITY * 4U;
        constexpr uint32_t wideBankHalfwords = 16384U;
        static_assert(4096U * (sizeof(int32_t) + 2U * sizeof(uint16_t)) <=
                          wideBankHalfwords * sizeof(uint16_t) &&
                      2048U * (sizeof(int32_t) + 4U * sizeof(uint16_t)) <=
                          wideBankHalfwords * sizeof(uint16_t) &&
                      4096U * sizeof(uint32_t) <= UNION_CAPACITY * sizeof(uint16_t),
                      "wide scan banks and compacted indices must fit their UB ranges");
        static_assert(UNION_TOPK + bankWords + 2048U <= UNION_CAPACITY,
                      "large scan staging must fit after the short union");
        static_assert(2048U * (sizeof(int32_t) + 2U * sizeof(uint16_t)) <=
                          bankWords * sizeof(int32_t) &&
                      1024U * (sizeof(int32_t) + 4U * sizeof(uint16_t)) <=
                          bankWords * sizeof(int32_t), "pool and scores must fit each bank");
        static_assert(1024U * sizeof(uint32_t) <= 4U * RANK_BINS * sizeof(uint32_t),
                      "compact scan indices must fit before histogram use");
        static_assert(512U * (sizeof(int32_t) + 6U * sizeof(uint16_t)) <=
                          bankWords * sizeof(uint16_t) &&
                      256U * (sizeof(int32_t) + UNION_MAX_ROUTES * sizeof(uint16_t)) <=
                          bankWords * sizeof(uint16_t),
                      "wide scores and pool must fit the smallest ping-pong bank");
        const bool wideRequest = routeCount > UNION_ROUTES;
        bool wideBanks = width <= pairHalfwords - wideBankHalfwords;
        bool borrowUnionTail = !wideBanks && count <= UNION_TOPK;
        const uint32_t smallTile = routeCount <= 2U ? 1024U : 512U;
        const bool limitDmaBurst = routeCount == 2U && batchSize_ >= 32U;
        uint32_t tile = wideBanks && !limitDmaBurst ? 4U * smallTile :
            (wideBanks || borrowUnionTail ? 2U * smallTile : smallTile);
        if (wideRequest) {
            constexpr uint32_t tileAlign = 128U;
            const uint32_t halfwordsPerToken = 2U + routeCount;
            constexpr uint32_t indexCapacity = UNION_CAPACITY * sizeof(uint16_t) / sizeof(uint32_t);
            const uint32_t pairTokens = (pairHalfwords - width) / halfwordsPerToken;
            const uint32_t pairTile = (pairTokens < indexCapacity ? pairTokens : indexCapacity) /
                tileAlign * tileAlign;
            const uint32_t fallbackHalfwords = count <= UNION_TOPK ? bankWords * 2U : bankWords;
            const uint32_t fallbackTile = fallbackHalfwords / halfwordsPerToken / tileAlign * tileAlign;
            wideBanks = pairTile >= fallbackTile;
            borrowUnionTail = !wideBanks && count <= UNION_TOPK;
            tile = wideBanks ? pairTile : fallbackTile;
        }
        auto unionSources = sourceBuf_.Get<int32_t>();
        LocalTensor<uint16_t> banks[2] = {
            wideBanks ? keys[width] : selected,
            wideBanks ? sourceLow[width] :
                (borrowUnionTail ? unionSources[UNION_TOPK].ReinterpretCast<uint16_t>() : selected[bankWords])};
        auto indices = wideBanks ? selected.ReinterpretCast<uint32_t>() :
            (borrowUnionTail ? unionSources[UNION_TOPK + bankWords].ReinterpretCast<uint32_t>() : rank);
        const bool considerSparse = wideRequest && budget <= (offloadEnd - offloadStart) / 4U;
        uint32_t bank = 0U;
        const uint32_t firstLength = offloadEnd - offloadStart < tile ? offloadEnd - offloadStart : tile;
        LoadRankedTile(banks[bank], poolBase, scoreBase, offloadStart, firstLength, tile, routeCount);
        for (uint32_t source = offloadStart; source < offloadEnd; source += tile) {
            const uint32_t length = offloadEnd - source < tile ? offloadEnd - source : tile;
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            const uint32_t next = source + tile;
            if (next < offloadEnd) {
                const uint32_t nextLength = offloadEnd - next < tile ? offloadEnd - next : tile;
                LoadRankedTile(banks[bank ^ 1U], poolBase, scoreBase, next, nextLength, tile, routeCount);
            }

            auto poolTile = banks[bank].ReinterpretCast<int32_t>();
            auto scoreTile = banks[bank][tile * 2U];
            // Only the last causal positions need per-candidate route bounds.
            const bool clipsRoutes = Mixed && source + length > firstVisible;
            if (!clipsRoutes && !considerSparse && routeCount > 1U) {
                asc_vf_call<FusedQuantLiManageUnionVF::MinRankedScores>(
                    (__ubuf__ uint16_t *)scoreTile.GetPhyAddr(), tile, routeCount, length);
            }
            asc_vf_call<FusedQuantLiManageUnionVF::CompactRankedPoolIndices>(
                (__ubuf__ uint32_t *)indices.GetPhyAddr(), (__ubuf__ uint32_t *)poolTile.GetPhyAddr(),
                length, budget);
            const uint32_t occupied = GetSpr<SpecialPurposeReg::AR>() / sizeof(uint32_t);
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
            if (occupied != 0U) {
                auto *indexAddr = (__ubuf__ uint32_t *)indices.GetPhyAddr();
                auto *poolAddr = (__ubuf__ int32_t *)poolTile.GetPhyAddr();
                auto *scoreAddr = (__ubuf__ uint16_t *)scoreTile.GetPhyAddr();
                auto *keyAddr = (__ubuf__ uint16_t *)keys.GetPhyAddr();
                auto *lowAddr = (__ubuf__ uint16_t *)sourceLow.GetPhyAddr();
                auto *highAddr = (__ubuf__ uint8_t *)sourceHigh.GetPhyAddr();
                if (clipsRoutes || (considerSparse && occupied <= length / 4U)) {
                    asc_vf_call<lim_simt::ScatterRankedVictimTile<true, Shared, Mixed>>(dim3(LIM_SIMT_THREADS),
                        indexAddr, poolAddr, scoreAddr, keyAddr, lowAddr, highAddr,
                        source, occupied, RANK_PROTECTED, tile, routeCount, (__gm__ uint32_t *)records,
                        (__gm__ const uint32_t *)offloadBitmap, kvBlockShift_, firstVisible);
                } else {
                    if (considerSparse) {
                        asc_vf_call<FusedQuantLiManageUnionVF::MinRankedScores>(scoreAddr, tile, routeCount, length);
                        PipeBarrier<PIPE_V>();
                    }
                    asc_vf_call<lim_simt::ScatterRankedVictimTile<false, Shared, Mixed>>(dim3(LIM_SIMT_THREADS),
                        indexAddr, poolAddr, scoreAddr, keyAddr, lowAddr, highAddr,
                        source, occupied, RANK_PROTECTED, tile, routeCount, (__gm__ uint32_t *)records,
                        (__gm__ const uint32_t *)offloadBitmap, kvBlockShift_, firstVisible);
                }
                // Retire readers of this bank before the next reuse.
                UnionSync<HardEvent::V_S>(HardEvent::V_S);
            }
            bank ^= 1U;
        }
#else
        (void)count;
        (void)records;
        GlobalTensor<uint32_t> bitmap;
        if constexpr (Mixed) bitmap.SetGlobalBuffer((__gm__ uint32_t *)offloadBitmap);
        for (uint32_t source = offloadStart; source < offloadEnd; ++source) {
            const uint32_t slot = static_cast<uint32_t>(cacheSlotsGm_.GetValue(poolBase + source));
            if (slot >= budget || sourceHigh.GetValue(slot) == RANK_PROTECTED) continue;
            uint32_t firstRoute = 0U;
            if constexpr (Mixed) {
                if (!IsMixedOffloaded(bitmap, source)) continue;
                if (source >= firstVisible) firstRoute = source - firstVisible + 1U;
            }
            uint16_t score = scoreWorkspaceGm_.GetValue(
                scoreBase + static_cast<uint64_t>(firstRoute) * scoreRowStride_ + source);
            for (uint32_t route = firstRoute + 1U; route < routeCount; ++route) {
                const uint16_t next = scoreWorkspaceGm_.GetValue(
                    scoreBase + static_cast<uint64_t>(route) * scoreRowStride_ + source);
                if (next < score) score = next;
            }
            keys.SetValue(slot, static_cast<uint16_t>(~score));
            sourceLow.SetValue(slot, static_cast<uint16_t>(source));
            sourceHigh.SetValue(slot, static_cast<uint8_t>(source >> 16U));
        }
        UnionSync<HardEvent::S_V>(HardEvent::S_V);
#endif
    }

    __aicore__ inline void FindRankedCutoff(
        __ubuf__ uint16_t *keyAddr, LocalTensor<uint32_t> rank, uint32_t width, uint32_t count)
    {
        // Wu's ranked policy takes the minimum score across routes and uses
        // two radix histogram passes. Complement the keys to reuse A5's TopK
        // histograms. Unused/protected entries rank at zero and are excluded
        // explicitly at the cutoff, where a real complemented key can be zero.
        using namespace VllmFastTopkb16gather;
        auto *histogram = (__ubuf__ uint32_t *)rank.GetPhyAddr();
        auto *high = histogram + RANK_BINS;
        auto *low = high + RANK_BINS;
        auto *cutoff = low + RANK_BINS;
        PipeBarrier<PIPE_V>();
        HistogramsHighVFImpl<uint16_t>(histogram, keyAddr, width / RANK_ALIGNMENT, true);
        PipeBarrier<PIPE_V>();
        FindHighTargetBinVFImpl(high, cutoff, histogram, width - count + 1U);
        PipeBarrier<PIPE_V>();
        HistogramsLowVFImpl<uint16_t>(histogram, keyAddr, high, width / RANK_ALIGNMENT, true);
        PipeBarrier<PIPE_V>();
        FindKthVFImpl(cutoff, histogram, high, low);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ExcludeZeroRankSentinels(
        __ubuf__ uint16_t *keyAddr, LocalTensor<uint8_t> sourceHigh,
        LocalTensor<uint16_t> cutoff, uint32_t width)
    {
        if (cutoff.GetValue(0U) == 0U) {
#if LIM_SIMT_POSTPROCESS
            asc_vf_call<lim_simt::ExcludeRankedSentinelTies>(
                dim3(LIM_SIMT_THREADS), keyAddr, (__ubuf__ uint8_t *)sourceHigh.GetPhyAddr(),
                width, RANK_PROTECTED);
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
#else
            for (uint32_t slot = 0U; slot < width; ++slot) {
                if (sourceHigh.GetValue(slot) >= RANK_PROTECTED)
                    pairInputBuf_.Get<uint16_t>().SetValue(slot, 1U);
            }
            UnionSync<HardEvent::S_V>(HardEvent::S_V);
#endif
        }
    }

    __aicore__ inline uint32_t CollectRankedSlots(uint32_t budget, uint32_t count)
    {
        auto keys = pairInputBuf_.Get<uint16_t>();
        auto sourceHigh = rankBuf_.Get<uint8_t>();
        auto selected = sourceHigh[RANK_SLOTS].ReinterpretCast<uint16_t>();
        auto rank = sourceHigh[RANK_SLOTS + UNION_CAPACITY * sizeof(uint16_t)].ReinterpretCast<uint32_t>();
        const uint32_t width = (budget + RANK_ALIGNMENT - 1U) / RANK_ALIGNMENT * RANK_ALIGNMENT;
        auto *keyAddr = (__ubuf__ uint16_t *)keys.GetPhyAddr();
        auto *cutoff = (__ubuf__ uint32_t *)rank[3U * RANK_BINS].GetPhyAddr();
        FindRankedCutoff(keyAddr, rank, width, count);
        using namespace VllmFastTopkb16gather;
        FindIdxGTOutputVFImpl((__ubuf__ uint16_t *)selected.GetPhyAddr(), keyAddr, 0U,
                             cutoff, width / 128U);
        const uint32_t better = GetSpr<SpecialPurposeReg::AR>() / sizeof(uint16_t);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        if (better >= count) return 0U;

        uint32_t found = better;
        ExcludeZeroRankSentinels(keyAddr, sourceHigh, rank[3U * RANK_BINS].ReinterpretCast<uint16_t>(), width);
        // After scanning, the tail of the key buffer can hold a larger
        // compacted tie list. The cutoff row remains in histogram scratch.
        constexpr uint32_t largeTieTile = 8192U;
        const bool useKeyTail = width <= UNION_CAPACITY * 4U - largeTieTile;
        const uint32_t tieTile = useKeyTail ? largeTieTile : 1024U;
        auto ties = useKeyTail ? keys[width] : rank.ReinterpretCast<uint16_t>();
        for (uint32_t slot = 0U; slot < width && found < count; slot += tieTile) {
            const uint32_t span = width - slot < tieTile ? width - slot : tieTile;
            FindIdxEQOutputVFImpl((__ubuf__ uint16_t *)ties.GetPhyAddr(), keyAddr + slot,
                                 static_cast<uint16_t>(slot), cutoff, span / 128U, true);
            const uint32_t matches = GetSpr<SpecialPurposeReg::AR>() / sizeof(uint16_t);
            if (matches == 0U) continue;
            const uint32_t append = matches < count - found ? matches : count - found;
#if LIM_SIMT_POSTPROCESS
            PipeBarrier<PIPE_V>();
            asc_vf_call<lim_simt::AppendRankedTies>(
                dim3(LIM_SIMT_THREADS), (__ubuf__ uint16_t *)selected.GetPhyAddr(),
                (__ubuf__ uint16_t *)ties.GetPhyAddr(), found, append);
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
#else
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
            for (uint32_t i = 0U; i < append; ++i)
                selected.SetValue(found + i, ties.GetValue(i));
            UnionSync<HardEvent::S_V>(HardEvent::S_V);
#endif
            found += append;
        }
        return found;
    }

    __aicore__ inline bool CommitNarrowRankedVictims(
        uint32_t batch, const SparseRequestMetadata &metadata, uint32_t count,
        LocalTensor<int32_t> sources, LocalTensor<int32_t> destinations,
        LocalTensor<int32_t> victimSources)
    {
        if (CollectRankedSlots(metadata.budget, count) != count) return false;
#if LIM_SIMT_REQUEST_META_CACHE
        (void)batch;
        const auto &update = metadata;
#else
        const uint32_t start = offloadStartsGm_.GetValue(batch);
        const uint32_t row = static_cast<uint32_t>(reqPoolEntriesGm_.GetValue(batch));
        const SparseRequestMetadata update{start, start + static_cast<uint32_t>(offloadedLensGm_.GetValue(batch)),
                                           row, ReadBudget(batch, row)};
#endif
        auto sourceLow = pairOutputBuf_.Get<uint16_t>();
        auto sourceHigh = rankBuf_.Get<uint8_t>();
        auto selected = sourceHigh[RANK_SLOTS].ReinterpretCast<uint16_t>();
        const uint64_t poolBase = static_cast<uint64_t>(update.poolRow) * poolStride_;
#if LIM_SIMT_POSTPROCESS
        auto valid = countBuf_.Get<uint32_t>()[1U];
        valid.SetValue(0U, 1U);
        UnionSync<HardEvent::S_V>(HardEvent::S_V);
        asc_vf_call<lim_simt::CommitRankedVictims>(dim3(LIM_SIMT_THREADS),
            (__gm__ int32_t *)cacheSlotsGm_[poolBase].GetPhyAddr(),
            (__ubuf__ uint16_t *)selected.GetPhyAddr(), (__ubuf__ uint16_t *)sourceLow.GetPhyAddr(),
            (__ubuf__ uint8_t *)sourceHigh.GetPhyAddr(), (__ubuf__ int32_t *)sources.GetPhyAddr(),
            (__ubuf__ int32_t *)destinations.GetPhyAddr(), (__ubuf__ int32_t *)victimSources.GetPhyAddr(),
            (__ubuf__ uint32_t *)valid.GetPhyAddr(), count, update.offloadStart, update.offloadEnd, update.budget);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        if (valid.GetValue(0U) == 0U) return false;
#else
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t slot = selected.GetValue(i);
            if (slot >= update.budget) return false;
            const uint32_t victim = (static_cast<uint32_t>(sourceHigh.GetValue(slot)) << 16U) |
                sourceLow.GetValue(slot);
            const uint32_t source = static_cast<uint32_t>(sources.GetValue(i));
            if (source < update.offloadStart || source >= update.offloadEnd ||
                victim < update.offloadStart || victim >= update.offloadEnd ||
                static_cast<uint32_t>(cacheSlotsGm_.GetValue(poolBase + victim)) != slot)
                return false;
            destinations.SetValue(i, static_cast<int32_t>(slot));
            victimSources.SetValue(i, static_cast<int32_t>(victim));
        }
        for (uint32_t i = 0U; i < count; ++i) {
            cacheSlotsGm_.SetValue(poolBase + static_cast<uint32_t>(victimSources.GetValue(i)),
                                   lim_pool_contract::INVALID_POOL_SLOT);
            cacheSlotsGm_.SetValue(poolBase + static_cast<uint32_t>(sources.GetValue(i)),
                                   destinations.GetValue(i));
        }
#endif
        PipeBarrier<PIPE_ALL>();
        return true;
    }

    __aicore__ inline void PrepareTopkMissPrefixes(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        const uint32_t lengths[UNION_ROUTES],
        uint32_t unionCount, LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<int32_t> allDestinations, bool reuseRankSources = false)
    {
        LocalTensor<int32_t> routePairs = reuseRankSources
            ? pairOutputBuf_.Get<int32_t>() : pairInputBuf_.Get<int32_t>();
#if LIM_SIMT_BATCHED_REPAIR
        static_assert(UNION_ROUTES == 4U && UNION_TOPK == lim_simt::REPAIR_TOPK,
            "batched repair must match the fixed route-pair workspace rows");
        // Each DMA owns a separate pairInput row. No route overwrites data
        // still being read by another route, so one MTE2_V wait is sufficient.
        const uint64_t requestPairBase =
            WorkspaceRouteRow(batch, queryStart, 0U) * UNION_PAIR_WORDS;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const uint32_t length = lengths[route];
            if (length != 0U) {
                const uint32_t pairOffset = route * UNION_PAIR_WORDS;
                DataCopyPad(
                    routePairs[pairOffset],
                    routePairsGm_[requestPairBase + pairOffset],
                    {1, length * 2U * static_cast<uint32_t>(sizeof(int32_t)),
                     0, 0, 0},
                    {false, 0, 0, 0});
            }
        }
        UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        asc_vf_call<lim_simt::RepairMissSlotsBatched>(
            dim3(LIM_SIMT_THREADS),
            (__ubuf__ int32_t *)routePairs.GetPhyAddr(),
            (__ubuf__ int32_t *)unionSources.GetPhyAddr(),
            (__ubuf__ int32_t *)unionDestinations.GetPhyAddr(),
            (__ubuf__ int32_t *)allDestinations.GetPhyAddr(),
            lengths[0], lengths[1], lengths[2], lengths[3], unionCount);
        // Complete pair reads before publication and the next request can
        // reuse their UB. Keep the existing final V_MTE3 ordering.
        UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
#else
        // pairInputBuf_ has 16384 int32 words. One 4096-word interleaved
        // route-pair row and four 2048-word destination prefixes are disjoint.
        const uint64_t requestPairBase =
            WorkspaceRouteRow(batch, queryStart, 0U) * UNION_PAIR_WORDS;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const uint32_t length = lengths[route];
            if (length == 0U) {
                continue;
            }
            const uint32_t pairOffset = route * UNION_PAIR_WORDS;
            DataCopyPad(
                routePairs,
                routePairsGm_[requestPairBase + pairOffset],
                {1, length * 2U * static_cast<uint32_t>(sizeof(int32_t)),
                 0, 0, 0},
                {false, 0, 0, 0});
            LocalTensor<int32_t> rowDestinations =
                allDestinations[route * UNION_TOPK];
#if LIM_SIMT_POSTPROCESS
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            asc_vf_call<lim_simt::RepairMissSlots>(
                dim3(LIM_SIMT_THREADS),
                (__ubuf__ int32_t *)routePairs.GetPhyAddr(),
                (__ubuf__ int32_t *)unionSources.GetPhyAddr(),
                (__ubuf__ int32_t *)unionDestinations.GetPhyAddr(),
                (__ubuf__ int32_t *)rowDestinations.GetPhyAddr(),
                length, unionCount);
            // Next route reuses routePairs for MTE2. Do not overwrite it
            // while the current VF still reads it. Final MTE3 publication
            // retains the existing V_MTE3 dependency.
            UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
#else
            UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            uint32_t unionCursor = 0U;
            for (uint32_t miss = 0U; miss < length; ++miss) {
                // BuildSortedMissPairs emits source IDs in ascending order,
                // matching the deduplicated union and the public source
                // prefix already published once by Stage 1.
                const int32_t source = routePairs.GetValue(miss * 2U + 1U);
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
#endif
        }
#endif
    }

    __aicore__ inline void PublishFinalOutputs(
        uint32_t batch, uint32_t queryStart,
        uint32_t routeCount,
        const uint32_t lengths[UNION_ROUTES],
        uint32_t count, LocalTensor<int32_t> countLocal,
        LocalTensor<int32_t> unionSources,
        LocalTensor<int32_t> unionDestinations,
        LocalTensor<int32_t> topkMissDestinations)
    {
        // Independent 32-byte scalar rows: no DMA source is overwritten
        // until the single completion wait at the end of this request.
        LocalTensor<int32_t> unionCountLocal = countLocal[32U];
        for (uint32_t route = 0U; route < routeCount; ++route) {
            countLocal.SetValue(route * 8U,
                                static_cast<int32_t>(lengths[route]));
        }
        unionCountLocal.SetValue(0U, static_cast<int32_t>(count));
        UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        for (uint32_t route = 0U; route < routeCount; ++route)
            DataCopyPad(
                routeStatusGm_[(queryStart + route) * 8U],
                countLocal[route *
                    fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE],
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        if (batchSize_ == 1U)
            DataCopyPad(
                unionCountsGm_[batch], unionCountLocal,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        else
            DataCopyPad(
                requestStatusGm_[batch * 8U], unionCountLocal,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        if (count != 0U) {
            const uint64_t unionOffset =
                static_cast<uint64_t>(batch) * outputCapacity_;
            const uint16_t unionBytes = static_cast<uint16_t>(
                count * static_cast<uint32_t>(sizeof(int32_t)));
            DataCopyPad(
                unionSourcesGm_[unionOffset], unionSources,
                {1, unionBytes, 0, 0});
            DataCopyPad(
                unionDestinationsGm_[unionOffset], unionDestinations,
                {1, unionBytes, 0, 0});
        }
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const uint64_t publicRow =
                (static_cast<uint64_t>(queryStart) + route) *
                fused_quant_li_manage_workspace::ATTENTION_CAPACITY;
            if (count != 0U && lengths[route] != 0U) {
                DataCopyPad(
                    topkSlotsGm_[publicRow],
                    topkMissDestinations[route * UNION_TOPK],
                    {1, static_cast<uint16_t>(lengths[route] * sizeof(int32_t)),
                     0, 0});
            }
        }
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void FillAttentionRows(
        uint32_t queryStart, uint32_t routeCount, int32_t value)
    {
        LocalTensor<int32_t> row = sourceBuf_.Get<int32_t>();
        Duplicate(
            row, value,
            fused_quant_li_manage_workspace::ATTENTION_CAPACITY);
        UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const uint64_t publicRow =
                (static_cast<uint64_t>(queryStart) + route) *
                fused_quant_li_manage_workspace::ATTENTION_CAPACITY;
            DataCopy(
                topkSlotsGm_[publicRow], row,
                fused_quant_li_manage_workspace::ATTENTION_CAPACITY);
            DataCopy(
                topkIndexGm_[publicRow], row,
                fused_quant_li_manage_workspace::ATTENTION_CAPACITY);
        }
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void PublishRequestMetadata(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        int32_t perQueryCount, int32_t copyCount)
    {
        LocalTensor<int32_t> values = countBuf_.Get<int32_t>();
        for (uint32_t route = 0U; route < routeCount; ++route) {
            values.SetValue(route * 8U, perQueryCount);
        }
        UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (uint32_t route = 0U; route < routeCount; ++route)
            DataCopyPad(
                routeStatusGm_[(queryStart + route) * 8U],
                values[route * 8U],
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);

        // Every UB source passed to MTE3 must be 32-byte aligned. Reuse the
        // first aligned scalar lane sequentially instead of addressing
        // values[4]/values[5], whose byte offsets are only 16/20.
        values.SetValue(0U, copyCount);
        UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (batchSize_ == 1U)
            DataCopyPad(
                unionCountsGm_[batch], values,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        else
            DataCopyPad(
                requestStatusGm_[batch * 8U], values,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void PublishError(uint32_t batch)
    {
        uint32_t safeStart = 0U, safeEnd = 0U;
        metadata_.SafeRouteRange(batch, safeStart, safeEnd);
        FillAttentionRows(safeStart, safeEnd - safeStart, -1);
        // An invalid Q can exceed the four-lane metadata scratch. Reuse one
        // aligned scalar source for every safe route, then publish the
        // request count through the same single-writer staging row.
        LocalTensor<int32_t> values = countBuf_.Get<int32_t>();
        values.SetValue(0U, 0);
        UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (uint32_t route = safeStart; route < safeEnd; ++route)
            DataCopyPad(routeStatusGm_[route * 8U], values,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        if (batchSize_ == 1U)
            DataCopyPad(unionCountsGm_[batch], values,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        else
            DataCopyPad(requestStatusGm_[batch * 8U], values,
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline bool ValidateSparse(
        uint32_t batch, uint32_t routeCount,
        uint32_t offloadStart, uint32_t &offloadEnd, uint32_t &finalLen,
        uint32_t &poolRow, uint32_t &budget)
    {
        const int32_t offloadLengthRaw = offloadedLensGm_.GetValue(batch);
        const int32_t finalRaw = finalSeqLengthsKvGm_.GetValue(batch);
        const int32_t poolRowRaw = reqPoolEntriesGm_.GetValue(batch);
        if (poolRowRaw < 0 ||
            poolRowRaw >= static_cast<int32_t>(poolSize_) ||
            offloadLengthRaw < static_cast<int32_t>(UNION_TOPK) ||
            offloadLengthRaw > static_cast<int32_t>(sourceCapacity_) ||
            finalRaw > static_cast<int32_t>(maxCandidateLen_) ||
            finalRaw < static_cast<int32_t>(routeCount) ||
            finalRaw > static_cast<int32_t>(sourceCapacity_)) {
            return false;
        }
        const uint32_t length = static_cast<uint32_t>(offloadLengthRaw);
        finalLen = static_cast<uint32_t>(finalRaw);
        poolRow = static_cast<uint32_t>(poolRowRaw);
        const uint32_t earliestVisible = finalLen - (routeCount - 1U);
        if (length > earliestVisible || offloadStart > earliestVisible - length) {
            return false;
        }
        const int32_t budgetRaw = numCacheTokensGm_.GetValue(batch);
        if (budgetRaw <= 0) return false;
        budget = static_cast<uint32_t>(budgetRaw);
        offloadEnd = offloadStart + length;
        return lim_cache_budget::Valid(budget, length, routeCount);
    }

    __aicore__ inline uint32_t MergeNarrowPairs(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        const uint32_t lengths[UNION_ROUTES], uint32_t total)
    {
        auto pairs = pairInputBuf_.Get<float>();
        auto merged = pairOutputBuf_.Get<float>();
        auto sources = sourceBuf_.Get<int32_t>();
        auto pairWords = pairs.ReinterpretCast<int32_t>();
        const uint64_t routeBase = WorkspaceRouteRow(batch, queryStart, 0U) * UNION_PAIR_WORDS;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const uint32_t length = lengths[route];
            if (length == 0U) continue;
            const uint32_t offset = route * UNION_PAIR_WORDS;
            DataCopyPad(pairWords[offset], routePairsGm_[routeBase + offset],
                {1, length * 2U * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0},
                {false, 0, 0, 0});
        }
        UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        MrgSort4Info params;
        params.elementLengths[0] = lengths[0];
        params.elementLengths[1] = lengths[1];
        params.elementLengths[2] = lengths[2];
        params.elementLengths[3] = lengths[3];
        params.ifExhaustedSuspension = false;
        params.validBit =
            (lengths[0] > 0U ? 0b0001 : 0U) |
            (lengths[1] > 0U ? 0b0010 : 0U) |
            (lengths[2] > 0U ? 0b0100 : 0U) |
            (lengths[3] > 0U ? 0b1000 : 0U);
        params.repeatTimes = 1;
        MrgSortSrcList<float> inputs;
        inputs.src1 = pairs;
        inputs.src2 = pairs[UNION_PAIR_WORDS];
        inputs.src3 = pairs[UNION_PAIR_WORDS * 2U];
        inputs.src4 = pairs[UNION_PAIR_WORDS * 3U];
        MrgSort<float>(merged, inputs, params);
        PipeBarrier<PIPE_V>();

        return Deduplicate(merged, total, sources);
    }

    __aicore__ inline bool PrepareNarrowSteady(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount, RankedSteady &request, bool helper)
    {
        uint32_t offloadEnd = 0U;
        uint32_t finalLen = 0U;
        uint32_t poolRow = 0U;
        uint32_t budget = 0U;
        const uint32_t offloadStart = offloadStartsGm_.GetValue(batch);
        if (!ValidateSparse(
                batch, routeCount, offloadStart, offloadEnd, finalLen, poolRow, budget)) {
            if (!helper) PublishError(batch);
            return false;
        }
        request.metadata = {offloadStart, offloadEnd, poolRow, budget};

        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        LocalTensor<int32_t> countLocal = countBuf_.Get<int32_t>();
        // Internal workspaces retain four fixed lanes per request, while the
        // public ABI is compact TND.  Read only the actually present lanes.
        for (uint32_t route = 0U; route < routeCount; ++route) {
            DataCopyPad(
                countLocal[route *
                    fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE],
                routeCountsGm_[
                    WorkspaceRouteRow(batch, queryStart, route) *
                    fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE],
                {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0},
                {false, 0, 0, 0});
        }
        UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);

        auto &lengths = request.lengths;
        uint32_t total = 0U;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const int32_t rawLength = countLocal.GetValue(
                route * fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE);
            if (rawLength < 0 || rawLength > static_cast<int32_t>(UNION_TOPK)) {
                if (!helper) PublishError(batch);
                return false;
            }
            const uint32_t length = static_cast<uint32_t>(rawLength);
            lengths[route] = length;
            total += length;
        }
        if (total == 0U) {
            if (!helper) {
                PublishFinalOutputs(batch, queryStart, routeCount, lengths,
                                    0U, countLocal, sources, sources, sources);
            }
            return false;
        }

        // Only the owner needs the union; the helper only builds score keys.
        if (helper) return true;
        UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        if (routeCount == 1U) {
            const uint64_t row = static_cast<uint64_t>(queryStart) * UNION_TOPK;
            DataCopyPad(sources, topkIndexGm_[row],
                {1U, total * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
            UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            request.count = total;
        } else {
            request.count = MergeNarrowPairs(batch, queryStart, routeCount, lengths, total);
        }
        if (request.count == 0U || request.count > total ||
            request.count > budget || request.count > outputCapacity_) {
            PublishError(batch);
            return false;
        }
        return true;
    }

    __aicore__ inline void FinishNarrowSteady(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount, const RankedSteady &request)
    {
        const auto &metadata = request.metadata;
        const auto &lengths = request.lengths;
        const uint32_t count = request.count;
        auto sources = sourceBuf_.Get<int32_t>();
        auto countLocal = countBuf_.Get<int32_t>();
        // Rank keys are dead after selection. Keep the staged updates in
        // pairInput, disjoint from the by-slot Source IDs in pairOutput.
        auto destinations = pairInputBuf_.Get<int32_t>();
        auto victimSources = destinations[UNION_CAPACITY];
        if (!CommitNarrowRankedVictims(batch, metadata, count, sources, destinations, victimSources)) {
            PublishError(batch);
            return;
        }
        if (routeCount == 1U) {
            PublishFinalOutputs(batch, queryStart, routeCount, lengths, count,
                                countLocal, sources, destinations, destinations);
            return;
        }
        // After commit, pairOutput can hold repair inputs, and the old
        // victim array can hold the repaired slot prefixes.
        PrepareTopkMissPrefixes(batch, queryStart, routeCount, lengths, count,
                                sources, destinations, victimSources, true);
        PublishFinalOutputs(batch, queryStart, routeCount, lengths, count,
                            countLocal, sources, destinations, victimSources);
    }

    __aicore__ inline void ProcessSparse(uint32_t batch, uint32_t queryStart, uint32_t routeCount)
    {
        RankedSteady request{};
        if (!PrepareNarrowSteady(batch, queryStart, routeCount, request, false)) return;
        const auto &metadata = request.metadata;
        InitializeRankedSlots(queryStart, routeCount, metadata.budget, true);
        ScanRankedSlots(batch, queryStart, routeCount, metadata.offloadStart, metadata.offloadEnd,
                        metadata.poolRow, metadata.budget, request.count);
        FinishNarrowSteady(batch, queryStart, routeCount, request);
    }

#if LIM_SIMT_POSTPROCESS
    __aicore__ inline void ExchangeRankedShard(GM_ADDR scratch, uint32_t budget, bool helper)
    {
        GlobalTensor<uint16_t> keysGm;
        GlobalTensor<uint16_t> lowGm;
        GlobalTensor<uint8_t> highGm;
        keysGm.SetGlobalBuffer((__gm__ uint16_t *)scratch);
        lowGm.SetGlobalBuffer((__gm__ uint16_t *)(scratch + RANK_SHARD_SLOTS * sizeof(uint16_t)));
        highGm.SetGlobalBuffer((__gm__ uint8_t *)(scratch + RANK_SHARD_SLOTS * 2U * sizeof(uint16_t)));
        const uint32_t width = (budget + RANK_ALIGNMENT - 1U) / RANK_ALIGNMENT * RANK_ALIGNMENT;
        auto keys = pairInputBuf_.Get<uint16_t>();
        auto sourceLow = pairOutputBuf_.Get<uint16_t>();
        auto sourceHigh = rankBuf_.Get<uint8_t>();
        if (helper) {
            UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            DataCopy(keysGm, keys, width);
            DataCopy(lowGm, sourceLow, width);
            DataCopy(highGm, sourceHigh, width);
            UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            return;
        }

        // Keep the original whole-table import for small budgets. At
        // larger budgets, use the idle selection/histogram area in chunks.
        const bool whole = width <= RANK_WHOLE_IMPORT_SLOTS;
        auto scratchRank = sourceHigh[RANK_SLOTS];
        auto shardKeys = whole ? keys[width] : scratchRank.ReinterpretCast<uint16_t>();
        auto shardLow = whole ? sourceLow[width] : shardKeys[RANK_SHARD_IMPORT_TILE];
        auto shardHigh = whole ? scratchRank : scratchRank[RANK_SHARD_IMPORT_TILE * 2U * sizeof(uint16_t)];
        const uint32_t tile = whole ? width : RANK_SHARD_IMPORT_TILE;
        for (uint32_t offset = 0U; offset < width; offset += tile) {
            const uint32_t count = width - offset < tile ? width - offset : tile;
            DataCopy(shardKeys, keysGm[offset], count);
            DataCopy(shardLow, lowGm[offset], count);
            DataCopy(shardHigh, highGm[offset], count);
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            asc_vf_call<lim_simt::MergeRankedShard>(
                dim3(LIM_SIMT_THREADS), (__ubuf__ uint16_t *)keys[offset].GetPhyAddr(),
                (__ubuf__ uint16_t *)sourceLow[offset].GetPhyAddr(),
                (__ubuf__ uint8_t *)sourceHigh[offset].GetPhyAddr(),
                (__ubuf__ uint16_t *)shardKeys.GetPhyAddr(),
                (__ubuf__ uint16_t *)shardLow.GetPhyAddr(),
                (__ubuf__ uint8_t *)shardHigh.GetPhyAddr(), count, RANK_PROTECTED);
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
        }
    }

public:
#if LIM_SIMT_POSTPROCESS
    __aicore__ inline void ProcessRankedShared(uint32_t lane, uint32_t lanes, GM_ADDR workspace)
    {
        const uint32_t batch = lane % batchSize_;
        const uint32_t shard = lane / batchSize_;
        const bool owner = shard == 0U;
        RankedSteady request{};
        uint32_t queryStart = 0U, queryEnd = 0U, routes = 0U;
        const bool valid = QueryRange(batch, queryStart, queryEnd, routes) && metadata_.Valid(batch, queryStart);
        const bool narrow = routes <= UNION_ROUTES;
        auto records = workspace + static_cast<uint64_t>(batch) * RANK_SHARED_ROW_BYTES;
        GlobalTensor<uint32_t> table;
        table.SetGlobalBuffer((__gm__ uint32_t *)records);
        const bool hasMiss = valid && (narrow
            ? PrepareNarrowSteady(batch, queryStart, routes, request, true)
            : PrepareWideSteady(batch, queryStart, routes, request, true));
        const auto &metadata = request.metadata;
        const uint32_t width = (metadata.budget + RANK_ALIGNMENT - 1U) / RANK_ALIGNMENT * RANK_ALIGNMENT;
        if (owner && hasMiss) {
            auto zero = pairInputBuf_.Get<uint32_t>();
            const uint32_t chunk = width < UNION_CAPACITY ? width : UNION_CAPACITY;
            UnionSync<HardEvent::S_V>(HardEvent::S_V);
            Duplicate(zero, 0U, chunk * 2U);
            UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            for (uint32_t slot = 0U; slot < width; slot += UNION_CAPACITY) {
                const uint32_t count = width - slot < UNION_CAPACITY ? width - slot : UNION_CAPACITY;
                DataCopy(table[slot * 2U], zero, count * 2U);
            }
            UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        AscendC::SyncAll();

        bool ready = false;
        if (owner && valid) {
            ready = narrow ? PrepareNarrowSteady(batch, queryStart, routes, request, false)
                           : PrepareWideSteady(batch, queryStart, routes, request, false);
        } else if (owner) {
            PublishError(batch);
        } else if (hasMiss) {
            // Reserve one owner for Union and use the remaining AIVs for
            // disjoint contiguous source ranges. The last range keeps the tail.
            constexpr uint32_t block = 4096U;
            const uint32_t shards = (lanes - 1U - batch) / batchSize_;
            const uint32_t length = metadata.offloadEnd - metadata.offloadStart;
            const uint32_t blocks = (length + block - 1U) / block;
            const uint32_t first = (shard - 1U) * blocks / shards * block;
            const uint32_t last = shard * blocks / shards * block;
            if (first < length && first < last) {
                const uint32_t end = last < length ? last : length;
                UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
                ScanRankedSlots<true>(batch, queryStart, routes, metadata.offloadStart + first,
                    metadata.offloadStart + end, metadata.poolRow, metadata.budget, 0U, records);
            }
        }
        AscendC::SyncAll();
        if (!ready) return;

        InitializeRankedSlots(queryStart, routes, metadata.budget, true);
        auto keys = pairInputBuf_.Get<uint16_t>();
        auto low = pairOutputBuf_.Get<uint16_t>();
        auto high = rankBuf_.Get<uint8_t>();
        auto staging = high[RANK_SLOTS].ReinterpretCast<uint32_t>();
        constexpr uint32_t tile = 2048U;
        static_assert(tile * 2U * sizeof(uint32_t) <= UNION_CAPACITY * sizeof(uint16_t));
        for (uint32_t slot = 0U; slot < width; slot += tile) {
            const uint32_t count = width - slot < tile ? width - slot : tile;
            DataCopy(staging, table[slot * 2U], count * 2U);
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            asc_vf_call<lim_simt::ImportRankedRecords>(dim3(LIM_SIMT_THREADS),
                (__ubuf__ uint32_t *)staging.GetPhyAddr(), (__ubuf__ uint16_t *)keys[slot].GetPhyAddr(),
                (__ubuf__ uint16_t *)low[slot].GetPhyAddr(), (__ubuf__ uint8_t *)high[slot].GetPhyAddr(),
                count, RANK_PROTECTED);
            UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        }
        if (narrow) FinishNarrowSteady(batch, queryStart, routes, request);
        else FinishWideSteady(batch, queryStart, routes, request);
    }
#endif

    // Entered by every AIV after QLI completes. There is at most one request
    // per pair, so the owner can keep its slot table in UB across the barrier.
    __aicore__ inline void ProcessRankedPair(uint32_t lane, GM_ADDR workspace)
    {
        const uint32_t batch = lane / 2U;
        const bool helper = (lane & 1U) != 0U;
        RankedSteady request{};
        uint32_t queryStart = 0U, queryEnd = 0U, routeCount = 0U;
        bool ready = false;
        if (batch < batchSize_) {
            if (QueryRange(batch, queryStart, queryEnd, routeCount) && metadata_.Valid(batch, queryStart)) {
                ready = routeCount <= UNION_ROUTES
                    ? PrepareNarrowSteady(batch, queryStart, routeCount, request, helper)
                    : PrepareWideSteady(batch, queryStart, routeCount, request, helper);
            } else if (!helper) {
                PublishError(batch);
            }
        }
        GM_ADDR scratch = workspace;
        if (ready) {
            scratch += static_cast<uint64_t>(batch) * RANK_SHARD_ROW_BYTES;
            const auto &metadata = request.metadata;
            const uint32_t length = metadata.offloadEnd - metadata.offloadStart;
            constexpr uint32_t splitAlignment = 2048U;
            const uint32_t split = metadata.offloadStart +
                (length / (2U * splitAlignment)) * splitAlignment;
            InitializeRankedSlots(queryStart, routeCount, metadata.budget, !helper);
            ScanRankedSlots(batch, queryStart, routeCount, helper ? split : metadata.offloadStart,
                            helper ? metadata.offloadEnd : split, metadata.poolRow,
                            metadata.budget, request.count);
            if (helper) ExchangeRankedShard(scratch, metadata.budget, true);
        }
        // Every helper's DMA is complete before owners import the tables.
        AscendC::SyncAll();
        if (ready && !helper) {
            ExchangeRankedShard(scratch, request.metadata.budget, false);
            if (routeCount <= UNION_ROUTES) {
                FinishNarrowSteady(batch, queryStart, routeCount, request);
            } else {
                FinishWideSteady(batch, queryStart, routeCount, request);
            }
        }
    }

private:
#endif

    // A3 ProcessGeneralizedSteady concatenates misses before SortAll.
    // Encode full source IDs as finite descending keys, retaining the source
    // itself as the pair payload for the existing vector deduplicator.
    __aicore__ inline bool SortSmallWide(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        const uint32_t lengths[UNION_MAX_ROUTES], uint32_t total,
        uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget, uint32_t &unionCount,
        bool publicPrefixes = false)
    {
#if !LIM_SIMT_POSTPROCESS
        (void)publicPrefixes;
#endif
        const uint32_t sortLength =
            fused_quant_li_manage_sort::SortLength(total);
        LocalTensor<float> input = pairInputBuf_.Get<float>();
        LocalTensor<float> workspace = pairOutputBuf_.Get<float>();
        LocalTensor<int32_t> pairs = input.ReinterpretCast<int32_t>();
        LocalTensor<uint32_t> words = workspace.ReinterpretCast<uint32_t>();
        Duplicate(words, 0U, sortLength * 2U);
        PipeBarrier<PIPE_V>();
        uint32_t offsets[UNION_MAX_ROUTES] = {0U};
        uint32_t storage = 0U;
        for (uint32_t route = 0U; route < routeCount; ++route) {
            if (lengths[route] == 0U) continue;
            storage = (storage + 7U) & ~7U;
            offsets[route] = storage;
            storage += lengths[route];
        }
        if (storage <= sortLength) {
            // A3's aligned vector build keeps zero-key gaps between routes.
            // The public miss-prefix already contains the ordered full IDs,
            // so load half as many words as the private interleaved pair row.
            LocalTensor<int32_t> routeSources = sourceBuf_.Get<int32_t>();
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                DataCopyPad(routeSources[offsets[route]],
                    topkIndexGm_[static_cast<uint64_t>(queryStart + route) * UNION_TOPK],
                    {1, lengths[route] * static_cast<uint32_t>(sizeof(int32_t)),
                     0, 0, 0}, {false, 0, 0, 0});
            }
            UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                const int32_t first = routeSources.GetValue(offsets[route]);
                const int32_t last = routeSources.GetValue(
                    offsets[route] + lengths[route] - 1U);
                if (first < 0 || static_cast<uint32_t>(first) < offloadStart || last < first ||
                    static_cast<uint32_t>(last) >= offloadEnd)
                    return false;
            }
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            LocalTensor<int32_t> keys = words.ReinterpretCast<int32_t>();
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                Muls(keys[offsets[route]], routeSources[offsets[route]],
                     -1, lengths[route]);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t route = 0U; route < routeCount; ++route) {
                if (lengths[route] == 0U) continue;
                const uint32_t offset = offsets[route];
                Adds(keys[offset], keys[offset], static_cast<int32_t>(
                    0x40000000U + lim_payload_layout::LONG_SOURCE_MASK),
                    lengths[route]);
                DataCopy(words[sortLength + offset],
                         routeSources[offset].ReinterpretCast<uint32_t>(),
                         (lengths[route] + 7U) & ~7U);
            }
            PipeBarrier<PIPE_V>();
        }
#if LIM_SIMT_POSTPROCESS
        else if (publicPrefixes) {
            // The alignment gaps do not fit the bucket. Read each public
            // row into aligned scratch, then pack exactly its live words.
            auto row = pairs.ReinterpretCast<uint32_t>();
            auto valid = countBuf_.Get<uint32_t>();
            valid.SetValue(0U, 1U);
            UnionSync<HardEvent::S_V>(HardEvent::S_V);
            uint32_t packed = 0U;
            for (uint32_t route = 0U; route < routeCount; ++route) {
                const uint32_t length = lengths[route];
                if (length == 0U) continue;
                DataCopyPad(pairs, topkIndexGm_[static_cast<uint64_t>(queryStart + route) * UNION_TOPK],
                    {1U, length * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
                UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                asc_vf_call<lim_simt::PackWideMissRow>(dim3(LIM_SIMT_THREADS),
                    (__ubuf__ uint32_t *)row.GetPhyAddr(), (__ubuf__ uint32_t *)words[packed].GetPhyAddr(),
                    (__ubuf__ uint32_t *)words[sortLength + packed].GetPhyAddr(),
                    (__ubuf__ uint32_t *)valid.GetPhyAddr(), length, offloadStart, offloadEnd,
                    0x40000000U + lim_payload_layout::LONG_SOURCE_MASK);
                UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                packed += length;
            }
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
            if (valid.GetValue(0U) == 0U) return false;
        }
#endif
        else {
            // Exact compaction remains necessary when alignment gaps cross the
            // selected bucket (for example, 4095 occurrences across six routes).
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
            uint32_t packed = 0U;
            for (uint32_t route = 0U; route < routeCount; ++route) {
                const uint32_t length = lengths[route];
                if (length == 0U) continue;
                DataCopyPad(
                    pairs, routePairsGm_[static_cast<uint64_t>(queryStart + route) *
                                         UNION_PAIR_WORDS],
                    {1, length * 2U * static_cast<uint32_t>(sizeof(int32_t)),
                     0, 0, 0}, {false, 0, 0, 0});
                UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                for (uint32_t position = 0U; position < length; ++position) {
                    const int32_t source = pairs.GetValue(position * 2U + 1U);
                    if (static_cast<uint32_t>(source) < offloadStart || static_cast<uint32_t>(source) >= offloadEnd)
                        return false;
                    words.SetValue(packed,
                        0x40000000U + lim_payload_layout::LONG_SOURCE_MASK -
                            static_cast<uint32_t>(source));
                    words.SetValue(sortLength + packed,
                                   static_cast<uint32_t>(source));
                    ++packed;
                }
                // The next route reuses the local input row for MTE2.
                UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            }
            UnionSync<HardEvent::S_V>(HardEvent::S_V);
        }
        fused_quant_li_manage_sort::SortAll(workspace, input, sortLength);
        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        unionCount = Deduplicate(workspace, total, sources);
        if (unionCount == 0U || unionCount > total ||
            unionCount > budget || unionCount > outputCapacity_)
            return false;

        UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        const uint64_t missBase = static_cast<uint64_t>(batch) * outputCapacity_;
        for (uint32_t copied = 0U; copied < unionCount;) {
            const uint32_t chunk = unionCount - copied < UNION_TOPK
                ? unionCount - copied : UNION_TOPK;
            DataCopyPad(
                unionSourcesGm_[missBase + copied], sources[copied],
                {1, static_cast<uint16_t>(chunk * sizeof(int32_t)), 0, 0});
            copied += chunk;
        }
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        return true;
    }

    __aicore__ inline int32_t ReadWideMergeSource(
        uint32_t queryStart, uint32_t route, uint32_t cursor, uint32_t length, bool dmaPrefixes)
    {
        const uint64_t row = static_cast<uint64_t>(queryStart) + route;
        if (!dmaPrefixes)
            return routePairsGm_.GetValue(row * UNION_PAIR_WORDS + cursor * 2U + 1U);

        // Read the TopK producer's ordered prefix via MTE2. Each route
        // owns a window in pairInputBuf_ until its cursor needs a refill.
        constexpr uint32_t chunk = UNION_TOPK / 2U;
        static_assert(UNION_MAX_ROUTES * chunk <= UNION_CAPACITY * 2U,
                      "wide merge route windows must fit pairInputBuf_");
        auto prefix = pairInputBuf_.Get<int32_t>()[route * chunk];
        const uint32_t local = cursor % chunk;
        if (local == 0U) {
            const uint32_t take = length - cursor < chunk ? length - cursor : chunk;
            UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(prefix, topkIndexGm_[row * UNION_TOPK + cursor],
                {1, take * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0}, {false, 0, 0, 0});
            UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        }
        return prefix.GetValue(local);
    }

    // A3's large-occurrence fallback joins the already source-ordered route
    // prefixes. Keep one head per route in scalar storage and stream unique
    // sources through one UB row. The original pair rows are never rewritten
    // into intermediate four-route groups.
    __aicore__ inline bool MergeWideSources(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        const uint32_t lengths[UNION_MAX_ROUTES], uint32_t offloadStart, uint32_t offloadEnd,
        uint32_t budget, uint32_t &unionCount, bool dmaPrefixes = false)
    {
        constexpr uint32_t NO_SOURCE = 0xffffffffU;
        uint32_t cursors[UNION_MAX_ROUTES] = {0U};
        uint32_t heads[UNION_MAX_ROUTES];
        for (uint32_t route = 0U; route < routeCount; ++route) {
            heads[route] = NO_SOURCE;
            if (lengths[route] == 0U) continue;
            const int32_t source = ReadWideMergeSource(queryStart, route, 0U, lengths[route], dmaPrefixes);
            if (static_cast<uint32_t>(source) < offloadStart || static_cast<uint32_t>(source) >= offloadEnd)
                return false;
            heads[route] = static_cast<uint32_t>(source);
        }
        const uint64_t missBase = static_cast<uint64_t>(batch) * outputCapacity_;
        LocalTensor<int32_t> sources = sourceBuf_.Get<int32_t>();
        uint32_t buffered = 0U;
        unionCount = 0U;
        while (true) {
            uint32_t next = NO_SOURCE;
            for (uint32_t route = 0U; route < routeCount; ++route)
                if (heads[route] < next) next = heads[route];
            if (next == NO_SOURCE) break;
            if (unionCount >= budget || unionCount >= outputCapacity_)
                return false;
            sources.SetValue(buffered++, static_cast<int32_t>(next));
            ++unionCount;
            for (uint32_t route = 0U; route < routeCount; ++route) {
                while (heads[route] == next) {
                    ++cursors[route];
                    if (cursors[route] == lengths[route]) {
                        heads[route] = NO_SOURCE;
                        break;
                    }
                    const int32_t source = ReadWideMergeSource(
                        queryStart, route, cursors[route], lengths[route], dmaPrefixes);
                    if (static_cast<uint32_t>(source) < offloadStart || static_cast<uint32_t>(source) >= offloadEnd ||
                        static_cast<uint32_t>(source) < next)
                        return false;
                    heads[route] = static_cast<uint32_t>(source);
                }
            }
            if (buffered == UNION_TOPK) {
                UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(unionSourcesGm_[missBase + unionCount - buffered],
                            sources, {1, static_cast<uint16_t>(
                                buffered * sizeof(int32_t)), 0, 0});
                UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                buffered = 0U;
            }
        }
        if (buffered != 0U) {
            UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(unionSourcesGm_[missBase + unionCount - buffered],
                        sources, {1, static_cast<uint16_t>(
                            buffered * sizeof(int32_t)), 0, 0});
            UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        return unionCount != 0U;
    }

    __aicore__ inline void LoadWideUpdateChunk(
        uint64_t missBase, uint64_t victimScratch, uint32_t offset,
        uint32_t length, LocalTensor<int32_t> incoming,
        LocalTensor<int32_t> victims, LocalTensor<int32_t> destinations,
        bool incomingResident = false)
    {
        // Complete the previous chunk's scalar/SIMT reads before reusing UB.
        UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
#if LIM_SIMT_POSTPROCESS
        UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
#endif
        const DataCopyExtParams copy{
            1, length * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        if (!incomingResident)
            DataCopyPad(incoming, unionSourcesGm_[missBase + offset], copy, pad);
        DataCopyPad(victims, routePairsGm_[victimScratch + offset], copy, pad);
        DataCopyPad(destinations, unionDestinationsGm_[missBase + offset], copy, pad);
#if LIM_SIMT_POSTPROCESS
        UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
#else
        UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
#endif
    }

#if LIM_SIMT_POSTPROCESS
    __aicore__ inline bool RunWideCheckedUpdates(
        uint64_t cacheBase, uint32_t count, uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget,
        LocalTensor<int32_t> incoming, LocalTensor<int32_t> victims,
        LocalTensor<int32_t> destinations, bool commit)
    {
        LocalTensor<uint32_t> validPrefix = countBuf_.Get<uint32_t>()[1U];
        validPrefix.SetValue(0U, count);
        UnionSync<HardEvent::S_V>(HardEvent::S_V);
        asc_vf_call<lim_simt::ApplyWideUpdatesChecked>(
            dim3(LIM_SIMT_THREADS),
            (__gm__ int32_t *)cacheSlotsGm_.GetPhyAddr(), cacheBase,
            (__ubuf__ int32_t *)incoming.GetPhyAddr(),
            (__ubuf__ int32_t *)destinations.GetPhyAddr(),
            (__ubuf__ int32_t *)victims.GetPhyAddr(),
            (__ubuf__ uint32_t *)validPrefix.GetPhyAddr(),
            count, offloadStart, offloadEnd, budget, commit);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        return validPrefix.GetValue(0U) == count;
    }
#endif

    __aicore__ inline bool ValidateWideUpdateRows(
        uint64_t cacheBase, uint32_t count, uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget,
        LocalTensor<int32_t> incoming, LocalTensor<int32_t> victims,
        LocalTensor<int32_t> destinations)
    {
#if LIM_SIMT_POSTPROCESS
        return RunWideCheckedUpdates(cacheBase, count, offloadStart, offloadEnd, budget,
                                     incoming, victims, destinations, false);
#else
        for (uint32_t index = 0U; index < count; ++index) {
            const int32_t source = incoming.GetValue(index);
            const int32_t victim = victims.GetValue(index);
            const int32_t slot = destinations.GetValue(index);
            if (static_cast<uint32_t>(source) < offloadStart || static_cast<uint32_t>(source) >= offloadEnd ||
                static_cast<uint32_t>(victim) < offloadStart || static_cast<uint32_t>(victim) >= offloadEnd ||
                slot < 0 || static_cast<uint32_t>(slot) >= budget ||
                source == victim)
                return false;
            if (cacheSlotsGm_.GetValue(
                    cacheBase + static_cast<uint32_t>(victim)) != slot)
                return false;
        }
        return true;
#endif
    }

    __aicore__ inline void CommitWideUpdateRows(
        uint64_t cacheBase, uint32_t count, LocalTensor<int32_t> incoming,
        LocalTensor<int32_t> victims, LocalTensor<int32_t> destinations)
    {
#if LIM_SIMT_POSTPROCESS
        asc_vf_call<lim_simt::CommitWideUpdates>(
            dim3(LIM_SIMT_THREADS),
            (__gm__ int32_t *)cacheSlotsGm_.GetPhyAddr(), cacheBase,
            (__ubuf__ int32_t *)incoming.GetPhyAddr(),
            (__ubuf__ int32_t *)destinations.GetPhyAddr(),
            (__ubuf__ int32_t *)victims.GetPhyAddr(), count);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
#else
        for (uint32_t index = 0U; index < count; ++index) {
            cacheSlotsGm_.SetValue(
                cacheBase + static_cast<uint32_t>(victims.GetValue(index)),
                lim_pool_contract::INVALID_POOL_SLOT);
            cacheSlotsGm_.SetValue(
                cacheBase + static_cast<uint32_t>(incoming.GetValue(index)),
                destinations.GetValue(index));
        }
#endif
    }

    __aicore__ inline bool ApplyWideUpdates(
        uint64_t missBase, uint64_t victimScratch, uint64_t cacheBase,
        uint32_t count, uint32_t offloadStart, uint32_t offloadEnd, uint32_t budget,
        bool incomingResident)
    {
        // MergeWideSources scalar-loads the original route-pair rows into
        // DCache. FindVictims then DMA-writes victim IDs over the same GM
        // range. PIPE_ALL/MTE3_S complete DMA but do not invalidate DCache:
        // a subsequent routePairsGm_.GetValue can return an old float key
        // (0x400xxxxx) and turn it into an out-of-range pool address.
        // Read update lists only from UB: retain a complete incoming union
        // when available, and reload every DMA-written victim/slot list.
        if (count <= UNION_CAPACITY) {
            // Victim selection releases both pair buffers; sourceBuf_ still
            // holds any complete incoming union retained by the union phase.
            // Keep <=8192 complete update rows in UB, validate once, then
            // commit without a second GM load. FindVictims never uses
            // sourceBuf_, so a complete union already held there stays live.
            LocalTensor<int32_t> incoming = sourceBuf_.Get<int32_t>();
            LocalTensor<int32_t> victims = pairInputBuf_.Get<int32_t>();
            LocalTensor<int32_t> destinations = pairOutputBuf_.Get<int32_t>();
            LoadWideUpdateChunk(missBase, victimScratch, 0U, count,
                                incoming, victims, destinations, incomingResident);
#if LIM_SIMT_POSTPROCESS
            return RunWideCheckedUpdates(cacheBase, count, offloadStart, offloadEnd, budget,
                                         incoming, victims, destinations, true);
#else
            if (!ValidateWideUpdateRows(cacheBase, count, offloadStart, offloadEnd, budget,
                                        incoming, victims, destinations))
                return false;
            CommitWideUpdateRows(cacheBase, count, incoming, victims, destinations);
            return true;
#endif
        }
        static_assert(3U * UNION_TOPK <= UNION_CAPACITY * 2U,
                      "wide update rows must fit pairInputBuf_");
        LocalTensor<int32_t> incoming = pairInputBuf_.Get<int32_t>();
        LocalTensor<int32_t> victims = incoming[UNION_TOPK];
        LocalTensor<int32_t> destinations = incoming[UNION_TOPK * 2U];

        // Validate every update before changing any pool entry. Apart from
        // bounding scalar addresses, this preserves request-level failure
        // atomicity if an internal source/slot list is malformed.
        for (uint32_t offset = 0U; offset < count; offset += UNION_TOPK) {
            const uint32_t length = count - offset < UNION_TOPK
                ? count - offset : UNION_TOPK;
            LoadWideUpdateChunk(missBase, victimScratch, offset, length,
                                incoming, victims, destinations);
            if (!ValidateWideUpdateRows(cacheBase, length, offloadStart, offloadEnd, budget,
                                        incoming, victims, destinations))
                return false;
        }
        for (uint32_t offset = 0U; offset < count; offset += UNION_TOPK) {
            const uint32_t length = count - offset < UNION_TOPK
                ? count - offset : UNION_TOPK;
            LoadWideUpdateChunk(missBase, victimScratch, offset, length,
                                incoming, victims, destinations);
            CommitWideUpdateRows(cacheBase, length, incoming, victims, destinations);
        }
        return true;
    }

    __aicore__ inline void PublishWideCounts(
        uint32_t batch, uint32_t queryStart, uint32_t routeCount,
        const uint32_t lengths[UNION_MAX_ROUTES], uint32_t count)
    {
        // Both pair buffers are dead after repair (also on the zero-miss
        // path). Give all Q<=14 rows independent 32-byte DMA sources without
        // changing the mature four-route countBuf_ allocation.
        LocalTensor<int32_t> value = pairInputBuf_.Get<int32_t>();
        Duplicate(value, 0, (routeCount + 1U) * 8U);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        for (uint32_t route = 0U; route < routeCount; ++route) {
            value.SetValue(route * 8U, static_cast<int32_t>(lengths[route]));
        }
        value.SetValue(routeCount * 8U, static_cast<int32_t>(count));
        UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(routeStatusGm_[queryStart * 8U], value,
            {1, static_cast<uint16_t>(routeCount * 32U), 0, 0});
        if (batchSize_ == 1U) {
            DataCopyPad(unionCountsGm_[batch], value[routeCount * 8U],
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        } else {
            DataCopyPad(requestStatusGm_[batch * 8U], value[routeCount * 8U],
                {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        }
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

#if LIM_SIMT_POSTPROCESS
    __aicore__ inline void RepairWideMissPrefixes(
        uint32_t queryStart, uint32_t routeCount,
        const uint32_t lengths[UNION_MAX_ROUTES], uint64_t missBase,
        uint32_t unionCount)
    {
        // Four source rows and four destination rows exactly fit pairInput.
        // The <=8192 union sources/destinations retained by ApplyWideUpdates
        // stay live in sourceBuf_/pairOutputBuf_ throughout every group.
        static_assert(UNION_ROUTES * UNION_TOPK * 2U == UNION_CAPACITY * 2U,
                      "wide repair rows must fit pairInputBuf_");
        LocalTensor<int32_t> routeSources = pairInputBuf_.Get<int32_t>();
        LocalTensor<int32_t> output = routeSources[UNION_CAPACITY];
        for (uint32_t group = 0U; group < routeCount; group += UNION_ROUTES) {
            uint32_t groupLengths[UNION_ROUTES] = {0U};
            uint32_t total = 0U;
            for (uint32_t lane = 0U; lane < UNION_ROUTES; ++lane) {
                const uint32_t route = group + lane;
                if (route >= routeCount) break;
                const uint32_t length = lengths[route];
                groupLengths[lane] = length;
                total += length;
                if (length != 0U)
                    DataCopyPad(routeSources[lane * UNION_TOPK],
                        topkIndexGm_[static_cast<uint64_t>(queryStart + route) * UNION_TOPK],
                        {1, length * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0},
                        {false, 0, 0, 0});
            }
            if (total == 0U) continue;
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
            if (unionCount <= UNION_CAPACITY) {
                asc_vf_call<lim_simt::RepairWideMissSlots>(
                    dim3(LIM_SIMT_THREADS),
                    (__ubuf__ int32_t *)routeSources.GetPhyAddr(),
                    (__ubuf__ int32_t *)sourceBuf_.Get<int32_t>().GetPhyAddr(),
                    (__ubuf__ int32_t *)pairOutputBuf_.Get<int32_t>().GetPhyAddr(),
                    (__ubuf__ int32_t *)output.GetPhyAddr(),
                    groupLengths[0], groupLengths[1], groupLengths[2], groupLengths[3],
                    unionCount);
            } else {
                asc_vf_call<lim_simt::RepairWideMissSlotsGm>(
                    dim3(LIM_SIMT_THREADS),
                    (__ubuf__ int32_t *)routeSources.GetPhyAddr(),
                    (__gm__ int32_t *)unionSourcesGm_[missBase].GetPhyAddr(),
                    (__gm__ int32_t *)unionDestinationsGm_[missBase].GetPhyAddr(),
                    (__ubuf__ int32_t *)output.GetPhyAddr(),
                    groupLengths[0], groupLengths[1], groupLengths[2], groupLengths[3],
                    unionCount);
            }
            UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            for (uint32_t lane = 0U; lane < UNION_ROUTES; ++lane) {
                const uint32_t length = groupLengths[lane];
                if (length != 0U)
                    DataCopyPad(
                        topkSlotsGm_[static_cast<uint64_t>(queryStart + group + lane) * UNION_TOPK],
                        output[lane * UNION_TOPK],
                        {1, static_cast<uint16_t>(length * sizeof(int32_t)), 0, 0});
            }
            UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
            UnionSync<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        }
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }
#endif

    // The existing Q1-4 vector union stays unchanged. Wide requests use a
    // fixed-bucket SortAll for small totals and an ordered k-way union otherwise.
    __aicore__ inline void DecodeWideRankedSlots(
        LocalTensor<uint16_t> selected, LocalTensor<int32_t> slots,
        LocalTensor<int32_t> victims, uint32_t count)
    {
        auto sourceLow = pairOutputBuf_.Get<uint16_t>();
        auto sourceHigh = rankBuf_.Get<uint8_t>();
#if LIM_SIMT_POSTPROCESS
        asc_vf_call<lim_simt::DecodeRankedVictims>(dim3(LIM_SIMT_THREADS),
            (__ubuf__ uint16_t *)selected.GetPhyAddr(), (__ubuf__ uint16_t *)sourceLow.GetPhyAddr(),
            (__ubuf__ uint8_t *)sourceHigh.GetPhyAddr(), (__ubuf__ int32_t *)slots.GetPhyAddr(),
            (__ubuf__ int32_t *)victims.GetPhyAddr(), count);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
#else
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t slot = selected.GetValue(i);
            slots.SetValue(i, static_cast<int32_t>(slot));
            victims.SetValue(i, (static_cast<uint32_t>(sourceHigh.GetValue(slot)) << 16U) |
                                    sourceLow.GetValue(slot));
        }
        UnionSync<HardEvent::S_V>(HardEvent::S_V);
#endif
    }

    __aicore__ inline bool ApplyLocalWideRanked(
        uint64_t missBase, uint64_t cacheBase, uint32_t count, uint32_t offloadStart,
        uint32_t offloadEnd, uint32_t budget, bool incomingResident)
    {
        if (CollectRankedSlots(budget, count) != count) return false;
        auto selected = rankBuf_.Get<uint8_t>()[RANK_SLOTS].ReinterpretCast<uint16_t>();
        auto slots = pairInputBuf_.Get<int32_t>();
        auto victims = slots[UNION_CAPACITY];
        DecodeWideRankedSlots(selected, slots, victims, count);
        // Rank keys and the by-slot Source IDs are dead after decoding.
        auto destinations = pairOutputBuf_.Get<int32_t>();
        DataCopy(destinations, slots, (count + 7U) / 8U * 8U);
        auto incoming = sourceBuf_.Get<int32_t>();
        const uint32_t bytes = count * sizeof(int32_t);
        if (!incomingResident) {
            DataCopyPad(incoming, unionSourcesGm_[missBase], {1U, bytes, 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        }
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
#if LIM_SIMT_POSTPROCESS
        if (!RunWideCheckedUpdates(cacheBase, count, offloadStart, offloadEnd, budget,
                                  incoming, victims, destinations, true))
            return false;
#else
        if (!incomingResident) UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        if (!ValidateWideUpdateRows(cacheBase, count, offloadStart, offloadEnd, budget,
                                   incoming, victims, destinations))
            return false;
        CommitWideUpdateRows(cacheBase, count, incoming, victims, destinations);
#endif
        UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        DataCopyPad(unionDestinationsGm_[missBase], destinations, {1U, bytes, 0U, 0U, 0U});
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        return true;
    }

    __aicore__ inline bool PublishLargeRankedVictims(
        uint64_t missBase, uint64_t victimScratch, uint32_t budget, uint32_t count)
    {
        // Compact the strict winners first, then cutoff ties in slot order.
        // Each pass streams bounded chunks while both by-slot tables stay live.
        constexpr uint32_t tile = 1024U;
        static_assert(tile * (sizeof(uint16_t) + 2U * sizeof(int32_t)) <= UNION_CAPACITY * sizeof(uint16_t));
        auto sourceHigh = rankBuf_.Get<uint8_t>();
        auto selected = sourceHigh[RANK_SLOTS].ReinterpretCast<uint16_t>();
        auto slots = selected[tile].ReinterpretCast<int32_t>();
        auto victims = slots[tile];
        auto rank = sourceHigh[RANK_SLOTS + UNION_CAPACITY * sizeof(uint16_t)].ReinterpretCast<uint32_t>();
        auto cutoff = rank[3U * RANK_BINS];
        auto *cutoffAddr = (__ubuf__ uint32_t *)cutoff.GetPhyAddr();
        auto *keys = (__ubuf__ uint16_t *)pairInputBuf_.Get<uint16_t>().GetPhyAddr();
        auto *indices = (__ubuf__ uint16_t *)selected.GetPhyAddr();
        const uint32_t width = (budget + RANK_ALIGNMENT - 1U) / RANK_ALIGNMENT * RANK_ALIGNMENT;
        FindRankedCutoff(keys, rank, width, count);
        using namespace VllmFastTopkb16gather;
        uint32_t written = 0U;
        for (uint32_t pass = 0U; pass < 2U; ++pass) {
            const bool ties = pass != 0U;
            if (ties) {
                UnionSync<HardEvent::V_S>(HardEvent::V_S);
                ExcludeZeroRankSentinels(keys, sourceHigh, cutoff.ReinterpretCast<uint16_t>(), width);
            }
            for (uint32_t slot = 0U; slot < width && written < count; slot += tile) {
                const uint32_t span = width - slot < tile ? width - slot : tile;
                if (ties) {
                    FindIdxEQOutputVFImpl(indices, keys + slot, static_cast<uint16_t>(slot),
                                         cutoffAddr, span / 128U, true);
                } else {
                    FindIdxGTOutputVFImpl(indices, keys + slot, static_cast<uint16_t>(slot),
                                         cutoffAddr, span / 128U);
                }
                const uint32_t matches = GetSpr<SpecialPurposeReg::AR>() / sizeof(uint16_t);
                if (matches == 0U) continue;
                if (!ties && matches >= count - written) return false;
                const uint32_t length = matches < count - written ? matches : count - written;
                UnionSync<HardEvent::V_S>(HardEvent::V_S);
                DecodeWideRankedSlots(selected, slots, victims, length);
                UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                const uint32_t bytes = length * sizeof(int32_t);
                DataCopyPad(routePairsGm_[victimScratch + written], victims, {1U, bytes, 0U, 0U, 0U});
                DataCopyPad(unionDestinationsGm_[missBase + written], slots, {1U, bytes, 0U, 0U, 0U});
                UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                written += length;
            }
        }
        return written == count;
    }

    __aicore__ inline bool PrepareWideSteady(uint32_t batch, uint32_t queryStart, uint32_t routeCount,
                                            RankedSteady &request, bool helper)
    {
        uint32_t offloadEnd = 0U, finalLen = 0U, poolRow = 0U, budget = 0U;
        const uint32_t offloadStart = offloadStartsGm_.GetValue(batch);
        if (!ValidateSparse(batch, routeCount, offloadStart, offloadEnd, finalLen,
                            poolRow, budget)) {
            if (!helper) PublishError(batch);
            return false;
        }
        request.metadata = {offloadStart, offloadEnd, poolRow, budget};
        auto &lengths = request.lengths;
        uint32_t total = 0U;
        constexpr uint32_t stride = fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE;
        auto rawCounts = pairInputBuf_.Get<int32_t>();
        DataCopy(rawCounts, routeCountsGm_[WorkspaceRouteRow(batch, queryStart, 0U) * stride],
                 routeCount * stride);
        UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const int32_t raw = rawCounts.GetValue(route * stride);
            if (raw < 0 || raw > static_cast<int32_t>(UNION_TOPK)) {
                if (!helper) PublishError(batch);
                return false;
            }
            lengths[route] = static_cast<uint32_t>(raw);
            total += lengths[route];
        }
        if (total == 0U) {
            if (!helper) PublishWideCounts(batch, queryStart, routeCount, lengths, 0U);
            return false;
        }
        if (helper) return true;
        auto &unionCount = request.count;
        const uint64_t missBase = static_cast<uint64_t>(batch) * outputCapacity_;
        const bool unionReady = total <= UNION_SMALL_MISS_OCCURRENCES
            ? SortSmallWide(batch, queryStart, routeCount, lengths, total,
                            offloadStart, offloadEnd, budget, unionCount, true)
            : MergeWideSources(batch, queryStart, routeCount, lengths,
                               offloadStart, offloadEnd, budget, unionCount, true);
        if (!unionReady) {
            PublishError(batch);
            return false;
        }

        request.incomingResident = total <= UNION_SMALL_MISS_OCCURRENCES || unionCount <= UNION_TOPK;
        return true;
    }

    __aicore__ inline void FinishWideSteady(uint32_t batch, uint32_t queryStart, uint32_t routeCount,
                                            const RankedSteady &request)
    {
        const auto &metadata = request.metadata;
        const auto &lengths = request.lengths;
        const uint32_t offloadStart = metadata.offloadStart;
        const uint32_t offloadEnd = metadata.offloadEnd;
        const uint32_t poolRow = metadata.poolRow;
        const uint32_t budget = metadata.budget;
        const uint32_t unionCount = request.count;
        const uint64_t missBase = static_cast<uint64_t>(batch) * outputCapacity_;
        const uint64_t cacheBase = static_cast<uint64_t>(poolRow) * poolStride_;
        const uint64_t victimScratch =
            static_cast<uint64_t>(queryStart) * UNION_PAIR_WORDS;
        const bool updated = unionCount <= UNION_CAPACITY
            ? ApplyLocalWideRanked(missBase, cacheBase, unionCount, offloadStart,
                                   offloadEnd, budget, request.incomingResident)
            : PublishLargeRankedVictims(missBase, victimScratch, budget, unionCount) &&
                  ApplyWideUpdates(missBase, victimScratch, cacheBase, unionCount,
                                   offloadStart, offloadEnd, budget, false);
        if (!updated) {
            PublishError(batch);
            return;
        }
        PipeBarrier<PIPE_ALL>();
#if LIM_SIMT_POSTPROCESS
        RepairWideMissPrefixes(queryStart, routeCount, lengths, missBase, unionCount);
#else
        for (uint32_t route = 0U; route < routeCount; ++route) {
            const uint64_t topkBase =
                static_cast<uint64_t>(queryStart + route) * UNION_TOPK;
            for (uint32_t index = 0U; index < lengths[route]; ++index) {
                const int32_t source = topkIndexGm_.GetValue(topkBase + index);
                if (static_cast<uint32_t>(source) >= offloadStart && static_cast<uint32_t>(source) < offloadEnd)
                    topkSlotsGm_.SetValue(
                        topkBase + index,
                        cacheSlotsGm_.GetValue(cacheBase +
                            static_cast<uint32_t>(source)));
            }
        }
#endif
        PublishWideCounts(batch, queryStart, routeCount, lengths, unionCount);
    }


    __aicore__ inline void ProcessSparseWide(uint32_t batch, uint32_t queryStart, uint32_t routeCount)
    {
        RankedSteady request{};
        if (!PrepareWideSteady(batch, queryStart, routeCount, request, false)) return;
        const auto &metadata = request.metadata;
        InitializeRankedSlots(queryStart, routeCount, metadata.budget, true);
        ScanRankedSlots(batch, queryStart, routeCount, metadata.offloadStart, metadata.offloadEnd,
                        metadata.poolRow, metadata.budget, request.count);
        FinishWideSteady(batch, queryStart, routeCount, request);
    }

    __aicore__ inline void RepairMissRows(
        uint32_t queryStart, uint32_t routes, const uint32_t lengths[UNION_MAX_ROUTES],
        uint64_t missBase, uint32_t count, uint64_t cacheBase)
    {
#if LIM_SIMT_POSTPROCESS
        (void)cacheBase;
        RepairWideMissPrefixes(queryStart, routes, lengths, missBase, count);
#else
        (void)missBase;
        (void)count;
        for (uint32_t route = 0; route < routes; ++route) {
            const uint64_t row = static_cast<uint64_t>(queryStart + route) * UNION_TOPK;
            for (uint32_t i = 0; i < lengths[route]; ++i) {
                const uint32_t source = static_cast<uint32_t>(topkIndexGm_.GetValue(row + i));
                topkSlotsGm_.SetValue(row + i, cacheSlotsGm_.GetValue(cacheBase + source));
            }
        }
#endif
    }

    struct MixedRequest {
        uint32_t batch;
        uint32_t queryStart;
        uint32_t routes;
        uint32_t finalLen;
        uint32_t offloadEnd;
        uint32_t poolRow;
        uint32_t budget;
        uint64_t cacheBase;
        uint64_t missBase;
        GlobalTensor<uint32_t> bitmap;
        bool firstFill;
    };

    __aicore__ inline bool ValidateMixedTopk(const MixedRequest &req)
    {
        const uint64_t base = static_cast<uint64_t>(req.queryStart) * UNION_TOPK;
#if LIM_SIMT_POSTPROCESS
        auto valid = countBuf_.Get<uint32_t>();
        valid.SetValue(0U, 1U);
        UnionSync<HardEvent::S_V>(HardEvent::S_V);
        asc_vf_call<lim_simt::ValidateMixedTopk>(
            dim3(LIM_SIMT_THREADS),
            (__gm__ int32_t *)topkIndexGm_[base].GetPhyAddr(),
            (__gm__ int32_t *)topkSlotsGm_[base].GetPhyAddr(),
            (__ubuf__ uint32_t *)valid.GetPhyAddr(), req.routes, req.finalLen, req.budget);
        UnionSync<HardEvent::V_S>(HardEvent::V_S);
        return valid.GetValue(0U) != 0U;
#else
        for (uint32_t route = 0; route < req.routes; ++route) {
            const uint32_t visible = req.finalLen - (req.routes - 1U - route);
            for (uint32_t i = 0; i < UNION_TOPK; ++i) {
                const uint64_t pos = base + route * UNION_TOPK + i;
                const int32_t source = topkIndexGm_.GetValue(pos);
                const int32_t slot = topkSlotsGm_.GetValue(pos);
                if (i >= visible ? (source != -1 || slot != -1) :
                    (static_cast<uint32_t>(source) >= visible ||
                     (slot != -1 && static_cast<uint32_t>(slot) >= req.budget)))
                    return false;
            }
        }
        return true;
#endif
    }

    __aicore__ inline bool IsMixedOffloaded(GlobalTensor<uint32_t> bitmap, uint32_t source) const
    {
        const uint32_t block = source >> kvBlockShift_;
        return ((bitmap.GetValue(block / 32U) >> (block % 32U)) & 1U) != 0U;
    }

    __aicore__ inline void LoadMixedMissChunk(
        const MixedRequest &req, LocalTensor<int32_t> local, uint32_t offset, uint32_t count)
    {
        UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        DataCopyPad(local, unionSourcesGm_[req.missBase + offset],
            {1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0}, {false, 0, 0, 0});
        UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
    }

    __aicore__ inline bool ValidateMixedMisses(
        const MixedRequest &req, uint32_t count, bool keepLocal)
    {
        auto scratch = pairInputBuf_.Get<int32_t>();
        for (uint32_t offset = 0; offset < count;) {
            const uint32_t length = keepLocal ? count :
                (count - offset < UNION_TOPK ? count - offset : UNION_TOPK);
            auto sources = keepLocal ? sourceBuf_.Get<int32_t>() : scratch;
            if (!keepLocal) LoadMixedMissChunk(req, sources, offset, length);
#if LIM_SIMT_POSTPROCESS
            auto valid = countBuf_.Get<uint32_t>();
            valid.SetValue(0U, 1U);
            UnionSync<HardEvent::S_V>(HardEvent::S_V);
            asc_vf_call<lim_simt::ValidateMixedMisses>(
                dim3(LIM_SIMT_THREADS), (__ubuf__ int32_t *)sources.GetPhyAddr(),
                (__gm__ uint32_t *)req.bitmap.GetPhyAddr(),
                (__gm__ int32_t *)cacheSlotsGm_[req.cacheBase].GetPhyAddr(),
                (__ubuf__ uint32_t *)valid.GetPhyAddr(), length, req.offloadEnd,
                kvBlockShift_, req.firstFill);
            UnionSync<HardEvent::V_S>(HardEvent::V_S);
            if (valid.GetValue(0U) == 0U) return false;
#else
            for (uint32_t i = 0; i < length; ++i) {
                const uint32_t source = static_cast<uint32_t>(sources.GetValue(i));
                if (source >= req.offloadEnd || !IsMixedOffloaded(req.bitmap, source) ||
                    (!req.firstFill && cacheSlotsGm_.GetValue(req.cacheBase + source) !=
                        lim_pool_contract::INVALID_POOL_SLOT))
                    return false;
            }
#endif
            offset += length;
        }
        return true;
    }

    __aicore__ inline bool FindMixedRankedVictims(
        const MixedRequest &req, uint32_t count, bool keepLocal)
    {
        InitializeRankedSlots(req.queryStart, req.routes, req.budget, true);
        const uint32_t firstVisible = req.finalLen - (req.routes - 1U);
        ScanRankedSlots<false, true>(req.batch, req.queryStart, req.routes, 0U, req.offloadEnd,
            req.poolRow, req.budget, count, nullptr, (GM_ADDR)req.bitmap.GetPhyAddr(), firstVisible);
        if (!keepLocal) {
            const uint64_t victimScratch = static_cast<uint64_t>(req.queryStart) * UNION_PAIR_WORDS;
            return PublishLargeRankedVictims(req.missBase, victimScratch, req.budget, count);
        }
        if (CollectRankedSlots(req.budget, count) != count) return false;
        auto selected = rankBuf_.Get<uint8_t>()[RANK_SLOTS].ReinterpretCast<uint16_t>();
        auto slots = pairInputBuf_.Get<int32_t>();
        auto victims = slots[UNION_CAPACITY];
        DecodeWideRankedSlots(selected, slots, victims, count);
        // The rank decoder still reads by-slot Source IDs from pairOutput.
        // After decoding, put the lists where mixed commit and repair expect them.
        auto output = pairOutputBuf_.Get<int32_t>();
        const uint32_t aligned = (count + 7U) / 8U * 8U;
        DataCopy(output, slots, aligned);
        DataCopy(output[UNION_CAPACITY], victims, aligned);
        return true;
    }

    __aicore__ inline void StoreMixedSources(
        uint64_t offset, LocalTensor<int32_t> sources, uint32_t count)
    {
        UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(unionSourcesGm_[offset], sources,
            {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0});
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline bool CompleteMixedFirstFill(
        const MixedRequest &req, uint32_t selected, bool keepLocal, bool continuousFirstFill)
    {
        auto scratch = pairInputBuf_.Get<int32_t>();
        auto sources = sourceBuf_.Get<int32_t>();
        if (keepLocal && selected != 0U) {
            UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            StoreMixedSources(req.missBase, sources, selected);
        }
        uint32_t cursor = 0U;
        // Keep the continuous spill on the DMA path. The mixed layout keeps
        // its existing scalar GM reader and cache handoff.
        const bool dmaSelected = continuousFirstFill && !keepLocal;
        if (!dmaSelected) {
            DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                DcciDst::CACHELINE_OUT>(unionSourcesGm_[req.missBase]);
        }
        auto selectedChunk = keepLocal ? sources : pairOutputBuf_.Get<int32_t>();
        if (dmaSelected) LoadMixedMissChunk(req, selectedChunk, 0U, UNION_TOPK);
        int32_t nextSelected = selected == 0U ? -1 : (keepLocal || dmaSelected
            ? selectedChunk.GetValue(0U) : unionSourcesGm_.GetValue(req.missBase));
        uint32_t written = selected;
        uint32_t buffered = 0U;
        const uint32_t blocks = req.offloadEnd >> kvBlockShift_;
        for (uint32_t word = 0; word * 32U < blocks && written < req.budget; ++word) {
            const uint32_t bits = req.bitmap.GetValue(word);
            if (bits == 0U) continue;
            for (uint32_t bit = 0; bit < 32U && written < req.budget; ++bit) {
                const uint32_t block = word * 32U + bit;
                if (block >= blocks || ((bits >> bit) & 1U) == 0U) continue;
                const uint32_t begin = block << kvBlockShift_;
                const uint32_t end = (block + 1U) << kvBlockShift_;
                for (uint32_t source = begin; source < end && written < req.budget; ++source) {
                    if (static_cast<int32_t>(source) == nextSelected) {
                        ++cursor;
                        if (cursor == selected) {
                            nextSelected = -1;
                        } else if (keepLocal) {
                            nextSelected = selectedChunk.GetValue(cursor);
                        } else if (dmaSelected) {
                            const uint32_t index = cursor % UNION_TOPK;
                            if (index == 0U) {
                                const uint32_t remaining = selected - cursor;
                                LoadMixedMissChunk(req, selectedChunk, cursor,
                                    remaining < UNION_TOPK ? remaining : UNION_TOPK);
                            }
                            nextSelected = selectedChunk.GetValue(index);
                        } else {
                            nextSelected = unionSourcesGm_.GetValue(req.missBase + cursor);
                        }
                        continue;
                    }
                    scratch.SetValue(buffered++, static_cast<int32_t>(source));
                    ++written;
                    if (buffered == UNION_TOPK) {
                        StoreMixedSources(req.missBase + written - buffered, scratch, buffered);
                        buffered = 0U;
                    }
                }
            }
        }
        if (buffered != 0U)
            StoreMixedSources(req.missBase + written - buffered, scratch, buffered);
        return written == req.budget;
    }

    __aicore__ inline void CommitMixedFirstFill(
        const MixedRequest &req, uint32_t selected, bool keepLocal, bool continuousFirstFill,
        uint32_t slotBase = 0U)
    {
        auto scratch = pairInputBuf_.Get<int32_t>();
        auto pool = cacheSlotsGm_[req.cacheBase];
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
            DcciDst::CACHELINE_OUT>(pool);
        UnionSync<HardEvent::S_V>(HardEvent::S_V);
        if (req.firstFill) lim_first_fill::ClearPool(pool, scratch, sourceCapacity_, UNION_TOPK);
        UnionSync<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        for (uint32_t offset = 0U; offset < req.budget; offset += UNION_TOPK) {
            const uint32_t count = req.budget - offset < UNION_TOPK ? req.budget - offset : UNION_TOPK;
            LoadMixedMissChunk(req, scratch, offset, count);
#if LIM_SIMT_POSTPROCESS
            // Retain the continuous first-fill scalar Pool stores.
            if (!continuousFirstFill) {
                UnionSync<HardEvent::MTE2_V>(HardEvent::MTE2_V);
                asc_vf_call<lim_simt::InstallFirstFillChunk>(
                    dim3(LIM_SIMT_THREADS), (__gm__ int32_t *)pool.GetPhyAddr(),
                    (__ubuf__ int32_t *)scratch.GetPhyAddr(), slotBase + offset, count);
                UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
                continue;
            }
#else
            (void)continuousFirstFill;
#endif
            for (uint32_t i = 0; i < count; ++i)
                pool.SetValue(static_cast<uint32_t>(scratch.GetValue(i)), static_cast<int32_t>(slotBase + offset + i));
        }
        PipeBarrier<PIPE_ALL>();
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
            DcciDst::CACHELINE_OUT>(pool);
        lim_first_fill::PublishDestinations(
            unionDestinationsGm_[req.missBase], scratch, req.budget, UNION_TOPK, slotBase);
        if (keepLocal && selected != 0U) {
            // Repair only the selected union. The later filler IDs are not
            // part of its ordered lookup.
            auto destinations = pairOutputBuf_.Get<int32_t>();
            Arange<int32_t>(destinations, static_cast<int32_t>(slotBase), 1, static_cast<int32_t>(UNION_CAPACITY));
            UnionSync<HardEvent::V_MTE2>(HardEvent::V_MTE2);
        }
        UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }

    __aicore__ inline void RepairContinuousFirstFillSlots(
        const MixedRequest &req, const uint32_t lengths[UNION_MAX_ROUTES])
    {
        auto sources = pairInputBuf_.Get<int32_t>();
        auto slots = pairOutputBuf_.Get<int32_t>();
        for (uint32_t route = 0U; route < req.routes; ++route) {
            const uint32_t count = lengths[route];
            if (count == 0U) continue;
            const uint64_t row = (static_cast<uint64_t>(req.queryStart) + route) * UNION_TOPK;
            UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
            DataCopyPad(sources, topkIndexGm_[row],
                {1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0}, {false, 0, 0, 0});
            UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t source = static_cast<uint32_t>(sources.GetValue(i));
                slots.SetValue(i, cacheSlotsGm_.GetValue(req.cacheBase + source));
            }
            UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopyPad(topkSlotsGm_[row], slots,
                {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0});
            UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
    }

    // Enumerate pages in logical order. Vectorize the token IDs within each
    // page and retain the sorted list in UB for the existing SIMT slot repair.
    __aicore__ inline bool SequentialFill(const MixedRequest &req)
    {
        auto sources = sourceBuf_.Get<int32_t>();
        const uint32_t blocks = req.offloadEnd >> kvBlockShift_;
        const uint32_t page = 1U << kvBlockShift_;
        uint32_t written = 0U;
        for (uint32_t word = 0U; word * 32U < blocks && written < req.budget; ++word) {
            const uint32_t bits = req.bitmap.GetValue(word);
            if (bits == 0U) continue;
            for (uint32_t bit = 0U; bit < 32U && written < req.budget; ++bit) {
                const uint32_t block = word * 32U + bit;
                if (block >= blocks || ((bits >> bit) & 1U) == 0U) continue;
                const uint32_t offset = written % UNION_CAPACITY;
                const uint32_t begin = block << kvBlockShift_;
                if (!req.firstFill && cacheSlotsGm_.GetValue(req.cacheBase + begin) >= 0) continue;
                if (page >= 8U) {
                    auto ids = sources[offset];
                    Arange<int32_t>(ids, static_cast<int32_t>(begin), 1, static_cast<int32_t>(page));
                } else {
                    // Sub-32-byte pages need unaligned scalar stores.
                    for (uint32_t i = 0U; i < page; ++i)
                        sources.SetValue(offset + i, static_cast<int32_t>(begin + i));
                }
                written += page;
                if (offset + page == UNION_CAPACITY || written == req.budget) {
                    UnionSync<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    StoreMixedSources(req.missBase + written - offset - page, sources, offset + page);
                    UnionSync<HardEvent::MTE3_V>(HardEvent::MTE3_V);
                }
            }
        }
        return written == req.budget;
    }

    __aicore__ inline bool ProcessBitmapRequest(
        uint32_t batch, uint32_t queryStart, uint32_t routes, bool firstFill, bool continuousFirstFill)
    {
        const uint32_t finalLen = static_cast<uint32_t>(finalSeqLengthsKvGm_.GetValue(batch));
        const uint32_t length = static_cast<uint32_t>(offloadedLensGm_.GetValue(batch));
        const uint32_t poolRow = static_cast<uint32_t>(reqPoolEntriesGm_.GetValue(batch));
        const uint32_t capacity = ReadBudget(batch, poolRow);
        const bool sequential = length < capacity;
        const uint32_t budget = sequential ? length : capacity;
        if (!lim_cache_budget::Valid(budget, length, routes) || length > finalLen ||
            budget > outputCapacity_)
            return false;
        const uint32_t end = (finalLen >> kvBlockShift_) << kvBlockShift_;
        const MixedRequest req{batch, queryStart, routes, finalLen, end, poolRow, budget,
            static_cast<uint64_t>(poolRow) * poolStride_, static_cast<uint64_t>(batch) * outputCapacity_,
            offloadBitmapGm_[static_cast<uint64_t>(batch) * tiling_->bitmapStrideWords], firstFill};
        // Mixed rows validate their decoded outputs before publishing the
        // count. Continuous first fill still uses its existing verifier.
        if (continuousFirstFill && !ValidateMixedTopk(req)) return false;

        constexpr uint32_t stride = fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE;
        auto rawCounts = pairInputBuf_.Get<int32_t>();
        DataCopy(rawCounts, routeCountsGm_[WorkspaceRouteRow(batch, queryStart, 0U) * stride], routes * stride);
        UnionSync<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        uint32_t lengths[UNION_MAX_ROUTES] = {};
        uint32_t total = 0U;
        for (uint32_t route = 0; route < routes; ++route) {
            // A failed mixed-row check is published as -1, which exceeds TOPK
            // after conversion to unsigned. Reject before the zero-miss exit.
            const uint32_t length = static_cast<uint32_t>(rawCounts.GetValue(route * stride));
            const uint32_t visible = finalLen - (routes - 1U - route);
            if (length > UNION_TOPK || length > visible) return false;
            lengths[route] = length;
            total += length;
        }
        UnionSync<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        if (sequential) {
            uint32_t cached = 0U;
            if (!firstFill && !lim_incremental::CountCached(req.bitmap, cacheSlotsGm_[req.cacheBase],
                                                          kvBlockShift_, length, finalLen, cached)) return false;
            const uint32_t copies = length - cached;
            if (copies != 0U) {
                auto append = req;
                append.budget = copies;
                if (!SequentialFill(append)) return false;
                CommitMixedFirstFill(append, copies, copies <= UNION_CAPACITY, false, cached);
                RepairMissRows(queryStart, routes, lengths, req.missBase, copies, req.cacheBase);
            } else if (total != 0U) {
                return false;
            }
            PublishWideCounts(batch, queryStart, routes, lengths, copies);
            return true;
        }
        if (total == 0U && !firstFill) {
            PublishWideCounts(batch, queryStart, routes, lengths, 0U);
            return true;
        }

        uint32_t count = 0U;
        if (total != 0U) {
            if (routes <= UNION_ROUTES) {
                count = MergeNarrowPairs(batch, queryStart, routes, lengths, total);
                if (count == 0U || count > total || count > budget) return false;
            } else if (total <= UNION_SMALL_MISS_OCCURRENCES) {
                if (!SortSmallWide(batch, queryStart, routes, lengths, total, 0U, end, budget, count))
                    return false;
            } else {
                if (!MergeWideSources(batch, queryStart, routes, lengths, 0U, end, budget, count,
                                      continuousFirstFill))
                    return false;
                if (count <= UNION_CAPACITY && count > UNION_TOPK)
                    LoadMixedMissChunk(req, sourceBuf_.Get<int32_t>(), 0U, count);
            }
        }
        const bool keepLocal = count <= UNION_CAPACITY;
        if (!ValidateMixedMisses(req, count, keepLocal)) return false;

        if (firstFill) {
            if (!CompleteMixedFirstFill(req, count, keepLocal, continuousFirstFill)) return false;
            CommitMixedFirstFill(req, count, keepLocal, continuousFirstFill);
        } else {
            if (!FindMixedRankedVictims(req, count, keepLocal)) return false;
            PipeBarrier<PIPE_ALL>();
            if (keepLocal) {
                auto sources = sourceBuf_.Get<int32_t>();
                auto destinations = pairOutputBuf_.Get<int32_t>();
                auto victims = destinations[UNION_CAPACITY];
#if LIM_SIMT_POSTPROCESS
                if (!RunWideCheckedUpdates(req.cacheBase, count, 0U, end, budget,
                                           sources, victims, destinations, true))
                    return false;
#else
                if (!ValidateWideUpdateRows(req.cacheBase, count, 0U, end, budget,
                                           sources, victims, destinations))
                    return false;
                CommitWideUpdateRows(req.cacheBase, count, sources, victims, destinations);
#endif
                // Reuse the narrow publication and occurrence repair while
                // both deduplicated arrays remain in UB.
                if (routes <= UNION_ROUTES) {
                    PipeBarrier<PIPE_ALL>();
#if LIM_SIMT_BATCHED_REPAIR
                    auto repaired = victims;
#else
                    auto repaired = pairInputBuf_.Get<int32_t>()[UNION_PAIR_WORDS];
#endif
                    PrepareTopkMissPrefixes(batch, queryStart, routes, lengths, count,
                                            sources, destinations, repaired);
                    PublishFinalOutputs(batch, queryStart, routes, lengths, count,
                        countBuf_.Get<int32_t>(), sources, destinations, repaired);
                    return true;
                }
                StoreMixedSources(req.missBase, sources, count);
                UnionSync<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                DataCopyPad(unionDestinationsGm_[req.missBase], destinations,
                    {1, static_cast<uint16_t>(count * sizeof(int32_t)), 0, 0});
                UnionSync<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            } else if (!ApplyWideUpdates(req.missBase, static_cast<uint64_t>(queryStart) * UNION_PAIR_WORDS,
                                        req.cacheBase, count, 0U, end, budget, false)) {
                return false;
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (continuousFirstFill && !keepLocal) {
            RepairContinuousFirstFillSlots(req, lengths);
        } else if (count != 0U) {
            RepairMissRows(queryStart, routes, lengths, req.missBase, count, req.cacheBase);
        }
        PublishWideCounts(batch, queryStart, routes, lengths, firstFill ? budget : count);
        return true;
    }

    __aicore__ inline void ProcessRequest(uint32_t batch)
    {
        const int32_t state = rowModesGm_.GetValue(batch);
        const int32_t mixedMode = state == lim_request_limits::IDENTITY_STATE ? mixedModesGm_.GetValue(batch) : 0;
        const bool continuousFirstFill = OwnsContinuousFirstFill(batch, state);
        if (mixedMode == 0 && !continuousFirstFill && state != UNION_ROW_MODE_SPARSE) return;
        uint32_t queryStart = 0U;
        uint32_t queryEnd = 0U;
        uint32_t routeCount = 0U;
        if (!QueryRange(batch, queryStart, queryEnd, routeCount)) {
            PublishError(batch);
            return;
        }

        if (!metadata_.Valid(batch)) {
            PublishError(batch);
            return;
        }
        if (mixedMode != 0 || continuousFirstFill) {
            // PrepareMetadata publishes the offload bitmap for continuous
            // requests too. Use the same first-fill code for either layout.
            const bool firstFill = continuousFirstFill || mixedMode == lim_request_limits::MIXED_FIRST_FILL;
            if (!ProcessBitmapRequest(batch, queryStart, routeCount, firstFill, continuousFirstFill))
                PublishError(batch);
        } else if (routeCount <= UNION_ROUTES) {
            ProcessSparse(batch, queryStart, routeCount);
        } else {
            ProcessSparseWide(batch, queryStart, routeCount);
        }
    }

    GlobalTensor<int32_t> routePairsGm_;
    GlobalTensor<int32_t> mixedModesGm_;
    GlobalTensor<uint32_t> offloadBitmapGm_;
    uint32_t kvBlockShift_ = 0U;
    GlobalTensor<int32_t> routeCountsGm_;
    GlobalTensor<uint16_t> scoreWorkspaceGm_;
    GlobalTensor<int32_t> actualSeqLengthsQueryGm_;
    GlobalTensor<int32_t> offloadedLensGm_;
    GlobalTensor<int32_t> offloadStartsGm_;
    GlobalTensor<int32_t> finalSeqLengthsKvGm_;
    GlobalTensor<int32_t> rowModesGm_;
    GlobalTensor<int32_t> reqPoolEntriesGm_;
    GlobalTensor<int32_t> cacheSlotsGm_;
    GlobalTensor<int32_t> numCacheTokensGm_;
    GlobalTensor<int32_t> unionSourcesGm_;
    GlobalTensor<int32_t> unionDestinationsGm_;
    GlobalTensor<int32_t> unionCountsGm_;
    GlobalTensor<int32_t> topkSlotsGm_;
    GlobalTensor<int32_t> topkIndexGm_;
    GlobalTensor<int32_t> perQueryMissCountsGm_;
    GlobalTensor<int32_t> requestStatusGm_;
    GlobalTensor<int32_t> routeStatusGm_;
    lim_request_contract::Metadata metadata_;
    const HisparseFusedQuantLightningIndexerManageTilingData *tiling_ = nullptr;
    TBuf<TPosition::VECCALC> pairInputBuf_;
    TBuf<TPosition::VECCALC> pairOutputBuf_;
    TBuf<TPosition::VECCALC> sourceBuf_;
    TBuf<TPosition::VECCALC> countBuf_;
    TBuf<TPosition::VECCALC> rankBuf_;
    uint32_t sourceCapacity_ = 0U;
    uint32_t poolStride_ = 0U;
    uint32_t outputCapacity_ = 0U;
    uint32_t scoreRowStride_ = 0U;
    uint32_t batchSize_ = 0U;
    uint32_t poolSize_ = 0U;
    uint32_t totalQueryRows_ = 0U;
    uint32_t maxCandidateLen_ = 0U;
    bool allowOrderedFirstFill_ = false;
};
} // namespace fused_quant_li_manage

#endif
