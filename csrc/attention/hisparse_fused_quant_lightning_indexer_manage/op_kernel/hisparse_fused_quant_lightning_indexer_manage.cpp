/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "kernel_operator.h"

#if (__CCE_AICORE__ == 310)
#include "arch35/hisparse_fused_quant_lightning_indexer_manage_impl.h"

extern "C" __global__ __aicore__ void hisparse_fused_quant_lightning_indexer_manage(
    GM_ADDR indexWeights, GM_ADDR queryDequantScale, GM_ADDR query,
    GM_ADDR indexKeyDequantScale, GM_ADDR indexKeyCache,
    GM_ADDR indexBlockTable, GM_ADDR residentBlockTable, GM_ADDR hotBlockTable,
    GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKey,
    GM_ADDR numValidRows, GM_ADDR isFirstFill, GM_ADDR reqPoolEntries,
    GM_ADDR cacheSlotsPool, GM_ADDR topkSrcIds, GM_ADDR topkDstSlots,
    GM_ADDR topkMissCounts, GM_ADDR missSrcIds, GM_ADDR missDstSlots,
    GM_ADDR missCounts, GM_ADDR cacheSlotsPoolOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)cacheSlotsPoolOut;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(HisparseFusedQuantLightningIndexerManageTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    GM_ADDR userWorkspace = GetUserWorkspace(workspace);

    const int32_t validRows = *reinterpret_cast<__gm__ const int32_t *>(numValidRows);
    if (validRows <= 0 || static_cast<uint32_t>(validRows) > tilingData.batchSize) return;
    constexpr uint64_t line = LIM_METADATA_CACHE_LINE_BYTES;
    const uint64_t metadataStride =
        (static_cast<uint64_t>(tilingData.batchSize) * sizeof(int32_t) + line - 1U) / line * line;
    tilingData.batchSize = static_cast<uint32_t>(validRows);
    const auto *queryEnds = reinterpret_cast<__gm__ const int32_t *>(actualSeqLengthsQuery);
    int32_t previous = 0;
    for (uint32_t b = 0; b < tilingData.batchSize; ++b) {
        const int32_t end = queryEnds[b];
        if (end < previous || static_cast<uint32_t>(end) > tilingData.totalQueryRows) {
            if ASCEND_IS_AIV {
                if (GetBlockIdx() == 0U) {
                    GlobalTensor<int32_t> counts;
                    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(missCounts));
                    constexpr uint32_t chunk = 256U;
                    TBuf<TPosition::VECCALC> buffer;
                    pipe.InitBuffer(buffer, chunk * sizeof(int32_t));
                    auto zeros = buffer.Get<int32_t>();
                    Duplicate(zeros, 0, chunk);
                    SyncPipes<HardEvent::V_MTE3>();
                    for (uint32_t offset = 0; offset < tilingData.batchSize; offset += chunk) {
                        const uint32_t remaining = tilingData.batchSize - offset;
                        const uint16_t bytes = static_cast<uint16_t>(
                            (remaining < chunk ? remaining : chunk) * sizeof(int32_t));
                        DataCopyPad(counts[offset], zeros, {1, bytes, 0, 0});
                    }
                    SyncPipes<HardEvent::MTE3_S>();
                }
            }
            return;
        }
        if (end - previous > static_cast<int32_t>(fused_quant_li_manage_workspace::ROUTES)) {
            tilingData.compactRouteRows = 1U;
        }
        previous = end;
    }
    tilingData.totalQueryRows = static_cast<uint32_t>(previous);
    GM_ADDR offloadSeqLengthsKey = userWorkspace + tilingData.metadataOffset;
    GM_ADDR numCacheTokens = offloadSeqLengthsKey + metadataStride;
    GM_ADDR requestState = numCacheTokens + metadataStride;
    GM_ADDR mixedRequests = requestState + metadataStride;
    GM_ADDR offloadStarts = mixedRequests + metadataStride;
    GM_ADDR offloadBitmap = offloadStarts + metadataStride;

    bool needsNonOffload = false;
    bool needsLegacyFirstFill = false;
    bool needsUnion = false;
    bool allContinuousSteady = true;
#if LIM_SIMT_POSTPROCESS
    const bool smallRankedBatch = tilingData.batchSize <= 8U &&
        tilingData.batchSize < tilingData.usedCoreNum;
    bool parallelRankedScan = smallRankedBatch ||
        (tilingData.batchSize >= 16U && tilingData.batchSize <= tilingData.usedCoreNum);
#endif
    if ASCEND_IS_AIV {
        PrepareMetadata(residentBlockTable, hotBlockTable, actualSeqLengthsQuery,
                        actualSeqLengthsKey, isFirstFill, reqPoolEntries, offloadSeqLengthsKey,
                        numCacheTokens, requestState, mixedRequests, offloadStarts, offloadBitmap, tilingData, pipe);
        AscendC::SyncAll();
        CrossCoreSetFlag<VllmFastQLICommon::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(METADATA_READY);
        const auto *states = reinterpret_cast<__gm__ const int32_t *>(requestState);
        const auto *mixed = reinterpret_cast<__gm__ const int32_t *>(mixedRequests);
#if LIM_SIMT_POSTPROCESS
        const auto *offloadLengths = reinterpret_cast<__gm__ const int32_t *>(offloadSeqLengthsKey);
        const auto *budgets = reinterpret_cast<__gm__ const int32_t *>(numCacheTokens);
#endif
        bool hasOrderedFirstFill = false;
        for (uint32_t b = 0; b < tilingData.batchSize; ++b) {
            const int32_t state = states[b];
            const bool firstFill = state == lim_request_limits::FIRST_FILL_STATE;
            const bool orderedFirstFill = firstFill &&
                lim_request_contract::UsesOrderedFirstFill(b == 0U ? 0 : queryEnds[b - 1U], queryEnds[b]);
            needsNonOffload |= !firstFill && state != lim_request_limits::STEADY_STATE && mixed[b] == 0;
            hasOrderedFirstFill |= orderedFirstFill;
            needsLegacyFirstFill |= firstFill && !orderedFirstFill;
            needsUnion |= state == lim_request_limits::STEADY_STATE || mixed[b] != 0;
            allContinuousSteady &= state == lim_request_limits::STEADY_STATE;
#if LIM_SIMT_POSTPROCESS
            if (parallelRankedScan) {
                const int32_t routes = queryEnds[b] - (b == 0U ? 0 : queryEnds[b - 1U]);
                const uint32_t maxRankBudget = !smallRankedBatch && routes <=
                    static_cast<int32_t>(fused_quant_li_manage::UNION_ROUTES)
                    ? fused_quant_li_manage::RANK_WHOLE_IMPORT_SLOTS : fused_quant_li_manage::RANK_SHARD_SLOTS;
                parallelRankedScan = state == lim_request_limits::STEADY_STATE && mixed[b] == 0 &&
                    routes > 0 && routes <= static_cast<int32_t>(fused_quant_li_manage::UNION_MAX_ROUTES) &&
                    offloadLengths[b] >= 65536 && budgets[b] > 0 &&
                    budgets[b] <= static_cast<int32_t>(maxRankBudget);
            }
#endif
        }
        // Keep one continuous first-fill publisher per batch when any
        // continuous first-fill request exceeds the ordered route limit.
        needsUnion |= hasOrderedFirstFill && !needsLegacyFirstFill;
    } else {
        CrossCoreWaitFlag(METADATA_READY);
    }

    {
        const uint64_t batchSize = tilingData.batchSize;
        const uint64_t routeRows = tilingData.routeStorageRows;
        // Keep constexpr workspace arithmetic expanded in device code, as in
        // the A5 reference: host-only constexpr helpers are used by tiling.
        const uint64_t pairOffset = routeRows *
            tilingData.scoreRowStride * sizeof(uint16_t);
        const uint64_t thresholdOffset = pairOffset +
            routeRows * TOPK * 2U * sizeof(int32_t);
        const uint64_t countOffset = thresholdOffset +
            routeRows * fused_quant_li_manage_workspace::THRESHOLD_STRIDE * sizeof(uint16_t);
        const uint64_t candidateScoreOffset =
            (countOffset + routeRows *
                fused_quant_li_manage_workspace::ROUTE_COUNT_STRIDE *
                sizeof(int32_t) + 31U) /
            32U * 32U;
        constexpr uint64_t s2Block = fused_quant_li_manage_workspace::S2_BLOCK;
        const uint64_t sourceBlocks =
            (static_cast<uint64_t>(tilingData.sourceCapacity) + s2Block - 1U) / s2Block;
        const uint64_t maxSegments = sourceBlocks / fused_quant_li_manage_workspace::MIN_TOPK_BLOCKS;
        const uint64_t candidateSegments =
            tilingData.sourceCapacity < fused_quant_li_manage_workspace::S2_SPLIT_MIN_TOKENS ? 1U :
            (maxSegments < tilingData.usedCoreNum
                ? maxSegments : tilingData.usedCoreNum);
        const uint64_t candidatePayloadOffset = candidateScoreOffset +
            routeRows * candidateSegments * TOPK * sizeof(uint16_t);
        const uint64_t candidateTagOffset = candidatePayloadOffset +
            routeRows * candidateSegments * TOPK * sizeof(uint32_t);
        GM_ADDR routePairRows = userWorkspace + pairOffset;
        GM_ADDR routeThresholds = userWorkspace + thresholdOffset;
        GM_ADDR routeMissCounts = userWorkspace + countOffset;
        GM_ADDR candidateScores = userWorkspace + candidateScoreOffset;
        GM_ADDR candidatePayloads = userWorkspace + candidatePayloadOffset;
        GM_ADDR candidateTags = userWorkspace + candidateTagOffset;

        fused_quant_li_manage::QuantLiMtpPhase qli(
            &pipe, &tilingData);
        qli.Init(
            indexWeights, query, queryDequantScale, actualSeqLengthsQuery,
            indexKeyCache, indexKeyDequantScale, actualSeqLengthsKey,
            reqPoolEntries, cacheSlotsPool, offloadSeqLengthsKey,
            offloadStarts, numCacheTokens, requestState, mixedRequests, offloadBitmap,
            indexBlockTable, routePairRows, topkDstSlots,
            topkSrcIds, routeThresholds, routeMissCounts, userWorkspace,
            candidateScores, candidatePayloads, candidateTags);
        qli.Process();

        if ASCEND_IS_AIV {
            AscendC::SyncAll();
            bool runPairRankedScan = false;
            bool runSharedRankedScan = false;
#if LIM_SIMT_POSTPROCESS
            // Candidate scores and payloads are dead after QLI's final join.
            // Reuse that interval only if it holds disjoint helper rows.
            runSharedRankedScan = parallelRankedScan && smallRankedBatch &&
                candidateTagOffset - candidateScoreOffset >=
                    batchSize * fused_quant_li_manage::RANK_SHARED_ROW_BYTES;
            runPairRankedScan = parallelRankedScan && !smallRankedBatch &&
                candidateTagOffset - candidateScoreOffset >=
                    batchSize * fused_quant_li_manage::RANK_SHARD_ROW_BYTES;
#endif
            NonOffloadPublisher nonOffload;
            FirstFillPublisher firstFill;
            fused_quant_li_manage::OrderedMissUnion unionManager;
            if ((GetBlockIdx() & 1U) == 0U) {
                if (needsNonOffload) {
                    pipe.Reset();
                    nonOffload.Init(
                        &pipe,
                        actualSeqLengthsQuery, actualSeqLengthsKey,
                        requestState, mixedRequests, isFirstFill, reqPoolEntries, cacheSlotsPool,
                        topkSrcIds, topkDstSlots, topkMissCounts,
                        missCounts, &tilingData);
                    nonOffload.Process(GetBlockIdx() / 2U,
                                       tilingData.usedCoreNum);
                    SyncPipes<HardEvent::MTE3_S>();
                }
            }
            if ((GetBlockIdx() & 1U) == 0U || runPairRankedScan || runSharedRankedScan) {
                if (needsLegacyFirstFill || needsUnion) pipe.Reset();
                if (needsLegacyFirstFill) {
                    firstFill.Init(
                        &pipe, userWorkspace, actualSeqLengthsQuery,
                        actualSeqLengthsKey, offloadSeqLengthsKey, offloadStarts, numCacheTokens,
                        requestState, reqPoolEntries, cacheSlotsPool, topkSrcIds,
                        topkDstSlots, topkMissCounts, missSrcIds, missDstSlots,
                        missCounts, &tilingData);
                    firstFill.Process(GetBlockIdx() / 2U,
                                      tilingData.usedCoreNum);
                    if (needsUnion) pipe.Reset();
                }
                if (needsUnion) {
                    unionManager.Init(
                        routePairRows, routeMissCounts,
                        userWorkspace, actualSeqLengthsQuery,
                        offloadSeqLengthsKey, offloadStarts, actualSeqLengthsKey,
                        requestState, mixedRequests, offloadBitmap, reqPoolEntries, cacheSlotsPool,
                        numCacheTokens, missSrcIds, missDstSlots,
                        missCounts, topkDstSlots, topkSrcIds,
                        topkMissCounts,
                        userWorkspace + tilingData.managementWorkspaceOffset,
                        userWorkspace + tilingData.managementWorkspaceOffset +
                            batchSize * fused_quant_li_manage_workspace::MANAGEMENT_ROW_STRIDE_BYTES,
                        tilingData.sourceCapacity, MISS_CAPACITY,
                        tilingData.scoreRowStride, tilingData.batchSize,
                        tilingData.poolSize, tilingData.totalQueryRows,
                        tilingData.sourceCapacity, !needsLegacyFirstFill, &tilingData, &pipe);
#if LIM_SIMT_POSTPROCESS
                    if (runSharedRankedScan) {
                        unionManager.ProcessRankedShared(GetBlockIdx(), tilingData.usedCoreNum * 2U, candidateScores);
                    } else if (runPairRankedScan) {
                        unionManager.ProcessRankedPair(GetBlockIdx(), candidateScores);
                    } else
#endif
                    {
                        unionManager.Process(GetBlockIdx() / 2U, tilingData.usedCoreNum);
                    }
                }
            }
            AscendC::SyncAll();
            if (GetBlockIdx() == 0U) {
                if (needsNonOffload) {
                    if (!needsLegacyFirstFill && !needsUnion) {
                        nonOffload.PublishHomogeneousCounts();
                    } else {
                        nonOffload.PublishCounts();
                    }
                }
                if (needsLegacyFirstFill) firstFill.PublishCounts();
                if (needsUnion) unionManager.PublishCounts(allContinuousSteady);
            }
        }
    }
}
#else
#include "arch22/hisparse_fused_quant_lightning_indexer_manage_impl.h"

template <int DT>
__global__ __aicore__ void hisparse_fused_quant_lightning_indexer_manage(
    __gm__ uint8_t *weights, __gm__ uint8_t *queryDequantScale,
    __gm__ uint8_t *query, __gm__ uint8_t *keyDequantScale,
    __gm__ uint8_t *key, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *residentBlockTable, __gm__ uint8_t *hotBlockTable,
    __gm__ uint8_t *actualSeqLengthsQuery, __gm__ uint8_t *actualSeqLengthsKey,
    __gm__ uint8_t *numValidRows, __gm__ uint8_t *isFirstFill,
    __gm__ uint8_t *reqPoolEntries, __gm__ uint8_t *cacheSlots,
    __gm__ uint8_t *topkSourceIds, __gm__ uint8_t *topkSlots,
    __gm__ uint8_t *topkMissCounts, __gm__ uint8_t *missSrcIds,
    __gm__ uint8_t *missDstSlots, __gm__ uint8_t *missCount,
    __gm__ uint8_t *cacheSlotsOut, __gm__ uint8_t *workspace,
    __gm__ uint8_t *tiling)
{
#if (__CCE_AICORE__ == 310) || (defined __DAV_310R6__) || (__CCE_AICORE__ == 200)
#else
    TPipe tPipe;
    (void)cacheSlotsOut;
    __gm__ uint8_t *user = GetUserWorkspace(workspace);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    LI_MTP_C8_COPY_TILING();
    const int32_t validRows = *reinterpret_cast<__gm__ int32_t *>(numValidRows);
    if (validRows <= 0 || static_cast<uint32_t>(validRows) > tiling_data->bSize) {
        return;
    }
    const uint32_t batchSize = static_cast<uint32_t>(validRows);
    auto queryEnds = reinterpret_cast<__gm__ int32_t *>(actualSeqLengthsQuery);
    // Reject out-of-range or descending boundaries before using any output offsets.
    // Empty intervals and over-limit route counts are isolated by PrepareMetadata.
    int32_t end = 0;
    for (uint32_t batch = 0U; batch < batchSize; ++batch) {
        const int32_t next = queryEnds[batch];
        if (next < end || static_cast<uint32_t>(next) > tiling_data->tSize) {
            if ASCEND_IS_AIV {
                if (GetBlockIdx() == 0U) {
                    GlobalTensor<int32_t> counts;
                    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(missCount));
                    TBuf<TPosition::VECCALC> zerosBuf;
                    tPipe.InitBuffer(zerosBuf, TABLE_TILE * sizeof(int32_t));
                    auto zeros = zerosBuf.Get<int32_t>();
                    Duplicate(zeros, 0, TABLE_TILE);
                    LIMtpC8ServiceVec::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                    for (uint32_t offset = 0; offset < batchSize; offset += TABLE_TILE) {
                        const uint32_t count = Min(batchSize - offset, TABLE_TILE);
                        LIMtpC8ServiceVec::CopyOut(counts[offset], zeros, count);
                    }
                    LIMtpC8ServiceVec::SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                }
            }
            return;
        }
        end = next;
    }
    const uint32_t totalQueries = static_cast<uint32_t>(end);
    auto offloadSeqLengthsKey = user +
        MtpC8Workspace::RouteCountOffset(GetBlockNum(), tiling_data->n1Size, tiling_data->bSize,
            tiling_data->tSize, tiling_data->cacheSlotsSize) +
        uint64_t(tiling_data->tSize) * MtpC8Workspace::ROUTE_COUNT_STRIDE * sizeof(int32_t);
    const uint64_t metadataBytes = MtpC8Workspace::MetadataStride(tiling_data->bSize) * sizeof(int32_t);
    auto cacheTokens = offloadSeqLengthsKey + metadataBytes;
    auto requestState = cacheTokens + metadataBytes;
    auto offloadStarts = requestState + metadataBytes;
    auto offloadBitmap = offloadStarts + metadataBytes;
    if ASCEND_IS_AIV {
        PrepareMetadata(residentBlockTable, hotBlockTable, actualSeqLengthsQuery, actualSeqLengthsKey,
                        isFirstFill, reqPoolEntries, cacheSlots, offloadSeqLengthsKey, cacheTokens,
                        requestState, offloadStarts, offloadBitmap, tiling_data, batchSize, tPipe);
        SyncAll();
        CrossCoreSetFlag<LIMtpC8Common::ConstInfo::FIA_SYNC_MODE2, PIPE_MTE3>(METADATA_READY);
    } else {
        CrossCoreWaitFlag(METADATA_READY);
    }
    // C8 唯一实例化: query/key int8 + bf16 index weights (W_T), fp16 dequant scales
    INVOKE_LI_MTP_C8_TOPK(int8_t, int8_t, bfloat16_t);
#endif
}
#endif
