/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Causal LightningIndexer scheduling, miss union, and cache update.
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "hisparse_fused_quant_lightning_indexer_manage_constants.h"
#include "hisparse_fused_quant_lightning_indexer_manage_template_tiling_key.h"
#include "hisparse_fused_quant_lightning_indexer_manage_kernel.h"
#include "hisparse_fused_quant_lightning_indexer_manage_union.h"
#include "hisparse_fused_quant_lightning_indexer_manage_workspace.h"

using namespace LIMtpC8Kernel;
using namespace AscendC;

namespace {
constexpr uint32_t TABLE_TILE = 256U;
constexpr uint32_t SCAN_GROUP = 64U;
constexpr uint32_t MASK_BYTES = 32U;
constexpr uint32_t BITMAP_WINDOW_BLOCKS = MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS * 32U;
// Separate from the existing score pipeline flags 0--3.
constexpr uint32_t METADATA_READY = 4U;

struct BlockMatches {
    uint32_t count = 0U;
    uint32_t begin = 0U;
    uint32_t end = 0U;
};

// Count matching columns and report the interval spanning the matches.
__aicore__ inline BlockMatches ScanBlocks(
    GlobalTensor<int32_t> table, uint32_t count, int32_t nullBlock, bool matchNull,
    LocalTensor<int32_t> ids, LocalTensor<uint32_t> columns,
    LocalTensor<uint8_t> mask, LocalTensor<uint32_t> matches,
    GlobalTensor<uint32_t> bitmap, LocalTensor<uint32_t> bitmapTile)
{
    BlockMatches result;
    GatherMaskParams gatherParams;
    gatherParams.src0BlockStride = 1;
    gatherParams.repeatTimes = 1;
    gatherParams.src0RepeatStride = 0;
    gatherParams.src1RepeatStride = 0;
    const uint32_t alignedCount = count & ~(SCAN_GROUP - 1U);
    for (uint32_t start = 0U; start < alignedCount; start += TABLE_TILE) {
        const uint32_t valid = Min(alignedCount - start, TABLE_TILE);
        DataCopyPad(ids, table[start],
                    {1, static_cast<uint16_t>(valid * sizeof(int32_t)), 0, 0},
                    {false, 0, 0, 0});
        LIMtpC8ServiceVec::SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        for (uint32_t offset = 0U; offset < valid; offset += SCAN_GROUP) {
            // A3 supports only EQ for int32 CompareScalar. Invert the
            // packed equality bits for the hot table without converting IDs.
            CompareScalar(mask, ids[offset], nullBlock, CMPMODE::EQ, SCAN_GROUP);
            PipeBarrier<PIPE_V>();
            if (!matchNull) {
                auto bits = mask.ReinterpretCast<uint16_t>();
                Not(bits, bits, SCAN_GROUP / 16U);
                PipeBarrier<PIPE_V>();
            }
            // One normal repeat consumes exactly 64 lanes of this mask.
            uint64_t matched = 0U;
            GatherMask(matches, columns, mask.ReinterpretCast<uint32_t>(), false, 0U,
                       gatherParams, matched);
            LIMtpC8ServiceVec::SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
            if (matchNull) {
                auto bits = mask.ReinterpretCast<uint32_t>();
                const uint32_t word = ((start + offset) % BITMAP_WINDOW_BLOCKS) / 32U;
                bitmapTile.SetValue(word, bits.GetValue(0U));
                bitmapTile.SetValue(word + 1U, bits.GetValue(1U));
            }
            if (matched != 0U) {
                if (result.count == 0U) {
                    result.begin = start + offset + matches.GetValue(0U);
                }
                result.count += static_cast<uint32_t>(matched);
                result.end = start + offset + matches.GetValue(static_cast<uint32_t>(matched) - 1U) + 1U;
            }
            if (matchNull || matched != 0U) {
                LIMtpC8ServiceVec::SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
            }
        }
        const uint32_t end = start + valid;
        if (matchNull && end % BITMAP_WINDOW_BLOCKS == 0U) {
            LIMtpC8ServiceVec::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            DataCopy(bitmap[(end - BITMAP_WINDOW_BLOCKS) / 32U], bitmapTile,
                     MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS);
            LIMtpC8ServiceVec::SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        LIMtpC8ServiceVec::SetWaitFlag<HardEvent::V_MTE2>(HardEvent::V_MTE2);
    }
    uint64_t tail = 0U;
    for (uint32_t column = alignedCount; column < count; ++column) {
        if ((table.GetValue(column) == nullBlock) == matchNull) {
            if (result.count == 0U) {
                result.begin = column;
            }
            ++result.count;
            result.end = column + 1U;
            if (matchNull) {
                tail |= uint64_t(1) << (column - alignedCount);
            }
        }
    }
    const uint32_t remaining = count % BITMAP_WINDOW_BLOCKS;
    if (matchNull && remaining != 0U) {
        if (alignedCount < count) {
            const uint32_t word = (alignedCount % BITMAP_WINDOW_BLOCKS) / 32U;
            bitmapTile.SetValue(word, static_cast<uint32_t>(tail));
            bitmapTile.SetValue(word + 1U, static_cast<uint32_t>(tail >> 32U));
        }
        LIMtpC8ServiceVec::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        const uint16_t bytes = static_cast<uint16_t>(((remaining + 31U) / 32U) * sizeof(uint32_t));
        DataCopyPad(bitmap[(count - remaining) / 32U], bitmapTile, {1, bytes, 0, 0});
        LIMtpC8ServiceVec::SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }
    return result;
}

__aicore__ inline void PrepareMetadata(
    __gm__ uint8_t *residentAddr, __gm__ uint8_t *hotAddr,
    __gm__ uint8_t *queryEndsAddr, __gm__ uint8_t *keyLengthsAddr,
    __gm__ uint8_t *firstFillAddr, __gm__ uint8_t *entriesAddr, __gm__ uint8_t *poolAddr,
    __gm__ uint8_t *lengthAddr, __gm__ uint8_t *capacityAddr, __gm__ uint8_t *stateAddr,
    __gm__ uint8_t *offloadStartAddr, __gm__ uint8_t *offloadBitmapAddr,
    const HisparseFusedQuantLightningIndexerManageTilingData *tilingData, uint32_t batchSize, TPipe &pipe,
    bool clearResidentMap = true)
{
    GlobalTensor<int32_t> resident, hot, queryEnds, keyLengths, firstFill, entries, pool;
    GlobalTensor<int32_t> lengths, capacities, states, offloadStarts;
    resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(residentAddr));
    hot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hotAddr));
    queryEnds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(queryEndsAddr));
    keyLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(keyLengthsAddr));
    firstFill.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(firstFillAddr));
    entries.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(entriesAddr));
    pool.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(poolAddr));
    lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lengthAddr));
    capacities.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(capacityAddr));
    states.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(stateAddr));
    offloadStarts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(offloadStartAddr));
    GlobalTensor<uint32_t> offloadBitmap;
    offloadBitmap.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(offloadBitmapAddr));

    if (GetBlockIdx() >= batchSize) {
        return;
    }
    TBuf<TPosition::VECCALC> idsBuf, columnsBuf, maskBuf, matchesBuf, outputBuf, bitmapBuf;
    pipe.InitBuffer(idsBuf, TABLE_TILE * sizeof(int32_t));
    pipe.InitBuffer(columnsBuf, SCAN_GROUP * sizeof(uint32_t));
    pipe.InitBuffer(maskBuf, MASK_BYTES);
    pipe.InitBuffer(matchesBuf, SCAN_GROUP * sizeof(uint32_t));
    pipe.InitBuffer(outputBuf, 32U * sizeof(int32_t));
    pipe.InitBuffer(bitmapBuf, MtpC8Workspace::OFFLOAD_BITMAP_WINDOW_WORDS * sizeof(uint32_t));
    auto ids = idsBuf.Get<int32_t>();
    auto columns = columnsBuf.Get<uint32_t>();
    auto mask = maskBuf.Get<uint8_t>();
    auto matches = matchesBuf.Get<uint32_t>();
    auto output = outputBuf.Get<int32_t>();
    auto bitmapTile = bitmapBuf.Get<uint32_t>();
    ArithProgression<int32_t>(columns.ReinterpretCast<int32_t>(), 0, 1, SCAN_GROUP);
    PipeBarrier<PIPE_V>();

    const uint32_t k = tilingData->kvBlockSize;
    const uint64_t bitmapStride = MtpC8Workspace::OffloadBitmapStride(tilingData->cacheSlotsSize, k);
    const uint32_t blockShift = 63U - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(k));
    const int32_t nullBlock = tilingData->nullBlock;
    for (uint32_t batch = GetBlockIdx(); batch < batchSize; batch += 2U * GetBlockNum()) {
        const int32_t begin = batch == 0U ? 0 : queryEnds.GetValue(batch - 1U);
        const uint32_t routes = static_cast<uint32_t>(queryEnds.GetValue(batch) - begin);
        const int32_t actual = keyLengths.GetValue(batch);
        const int32_t row = entries.GetValue(batch);
        const int32_t fill = firstFill.GetValue(batch);
        uint32_t length = 0U;
        uint32_t capacity = 0U;
        uint32_t offloadStart = 0U;
        int32_t state = 0;
        if (routes >= 1U && routes <= HisparseLIMQuantConfig::MAX_ROUTES &&
            actual >= static_cast<int32_t>(routes) &&
            static_cast<uint32_t>(actual) <= tilingData->s2Size &&
            row >= 0 && static_cast<uint32_t>(row) < tilingData->poolSize &&
            (fill == 0 || fill == 1)) {
            const uint32_t blocks = (static_cast<uint32_t>(actual) + k - 1U) >> blockShift;
            const uint64_t base = uint64_t(batch) * tilingData->residentBlocks;
            if (blocks <= tilingData->residentBlocks &&
                ((static_cast<uint32_t>(actual) & (k - 1U)) == 0U ||
                 resident.GetValue(base + blocks - 1U) != nullBlock)) {
                const auto offloaded = ScanBlocks(resident[base], blocks, nullBlock, true,
                                                  ids, columns, mask, matches,
                                                  offloadBitmap[uint64_t(batch) * bitmapStride], bitmapTile);
                length = offloaded.count * k;
                if (length == 0U) {
                    state = HisparseLIMQuantConfig::REQUEST_STATE_NON_OFFLOAD;
                    // QLIH defers all persistent map changes to FE.
                    if (clearResidentMap && fill == 1) {
                        auto rowSlots = pool[uint64_t(row) * tilingData->cacheSlotsSize];
                        InitGlobalMemory(rowSlots, tilingData->cacheSlotsSize, INT32_MIN);
                    }
                } else {
                    const auto hotBlocks = ScanBlocks(hot[uint64_t(batch) * tilingData->hotBlocks],
                        tilingData->hotBlocks, nullBlock, false, ids, columns, mask, matches,
                        offloadBitmap, bitmapTile);
                    const uint64_t budget = uint64_t(hotBlocks.count) * k;
                    const uint32_t maxTopk = routes * HisparseLIMQuantConfig::TOPK;
                    if (hotBlocks.end == hotBlocks.count && length < budget &&
                        budget <= HisparseLIMQuantConfig::MAX_CACHE_TOKENS) {
                        capacity = static_cast<uint32_t>(budget);
                        state = fill == 1 ? HisparseLIMQuantConfig::REQUEST_STATE_MIXED_FIRST_FILL
                                          : HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY;
                    } else if (hotBlocks.end == hotBlocks.count && length >= HisparseLIMQuantConfig::TOPK &&
                        budget > 0U && budget <= length && budget <= HisparseLIMQuantConfig::MAX_CACHE_TOKENS &&
                        (length <= maxTopk ? budget == length : budget >= maxTopk)) {
                        capacity = static_cast<uint32_t>(budget);
                        if (k >= HisparseLIMQuantConfig::MIN_CONTIGUOUS_KV_BLOCK_SIZE &&
                            offloaded.end - offloaded.begin == offloaded.count &&
                            offloaded.end * k <= static_cast<uint32_t>(actual) - routes + 1U) {
                            offloadStart = offloaded.begin * k;
                            state = fill == 1 ? HisparseLIMQuantConfig::REQUEST_STATE_FIRST_DECODE
                                              : HisparseLIMQuantConfig::REQUEST_STATE_STEADY;
                        } else {
                            state = fill == 1 ? HisparseLIMQuantConfig::REQUEST_STATE_MIXED_FIRST_FILL
                                              : HisparseLIMQuantConfig::REQUEST_STATE_MIXED_STEADY;
                        }
                    }
                }
            }
        }
        output.SetValue(0U, state);
        output.SetValue(8U, static_cast<int32_t>(length));
        output.SetValue(16U, static_cast<int32_t>(capacity));
        output.SetValue(24U, static_cast<int32_t>(offloadStart));
        LIMtpC8ServiceVec::SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        DataCopyPad(states[batch], output, {1, sizeof(int32_t), 0, 0});
        DataCopyPad(lengths[batch], output[8U], {1, sizeof(int32_t), 0, 0});
        DataCopyPad(capacities[batch], output[16U], {1, sizeof(int32_t), 0, 0});
        DataCopyPad(offloadStarts[batch], output[24U], {1, sizeof(int32_t), 0, 0});
        LIMtpC8ServiceVec::SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
    }
    pipe.Reset();
}
} // namespace

// Standard LI has already written both TopK outputs.  A homogeneous state=-3
// owner only needs to publish zero request/route miss counts, so it can avoid
// constructing the full union/sort implementation and its UB layout.
__aicore__ inline bool FinalizeStandardCounts(
    __gm__ uint8_t *requestStateAddr, __gm__ uint8_t *actualSeqQueryAddr,
    __gm__ uint8_t *actualSeqKeyAddr, __gm__ uint8_t *reqPoolEntriesAddr,
    __gm__ uint8_t *missCountAddr, __gm__ uint8_t *topkMissCountsAddr,
    uint32_t batchSize, uint32_t totalQueries, uint32_t first,
    uint32_t stride, uint32_t sourceCapacity, uint32_t poolSize, TPipe *pipe)
{
    GlobalTensor<int32_t> states;
    GlobalTensor<int32_t> queryEnds;
    GlobalTensor<int32_t> keyLengths;
    GlobalTensor<int32_t> entries;
    GlobalTensor<int32_t> requestCounts;
    GlobalTensor<int32_t> routeCounts;
    states.SetGlobalBuffer((__gm__ int32_t *)requestStateAddr);
    queryEnds.SetGlobalBuffer((__gm__ int32_t *)actualSeqQueryAddr);
    keyLengths.SetGlobalBuffer((__gm__ int32_t *)actualSeqKeyAddr);
    entries.SetGlobalBuffer((__gm__ int32_t *)reqPoolEntriesAddr);
    requestCounts.SetGlobalBuffer((__gm__ int32_t *)missCountAddr);
    routeCounts.SetGlobalBuffer((__gm__ int32_t *)topkMissCountsAddr);

    // Validate every request assigned to this owner before allocating UB or
    // publishing output.  Mixed owners retain the established union path.
    for (uint32_t batch = first; batch < batchSize; batch += stride) {
        const uint32_t queryStart = batch == 0U
            ? 0U : static_cast<uint32_t>(queryEnds.GetValue(batch - 1U));
        const uint32_t queryEnd =
            static_cast<uint32_t>(queryEnds.GetValue(batch));
        const int32_t actual = keyLengths.GetValue(batch);
        const int32_t row = entries.GetValue(batch);
        if (states.GetValue(batch) != HisparseLIMQuantConfig::REQUEST_STATE_NON_OFFLOAD ||
            queryEnd <= queryStart || queryEnd > totalQueries ||
            queryEnd - queryStart > HisparseLIMQuantConfig::MAX_ROUTES ||
            (batch + 1U == batchSize && queryEnd != totalQueries) ||
            actual < static_cast<int32_t>(queryEnd - queryStart) ||
            actual > static_cast<int32_t>(sourceCapacity) ||
            row < 0 || static_cast<uint32_t>(row) >= poolSize) {
            return false;
        }
    }

    TBuf<TPosition::VECCALC> countBuf;
    pipe->InitBuffer(countBuf, 16U * sizeof(int32_t));
    LocalTensor<int32_t> zeros = countBuf.Get<int32_t>();
    Duplicate(zeros, 0, 16U);
    PipeBarrier<PIPE_V>();
    LIMtpC8ServiceVec::SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    for (uint32_t batch = first; batch < batchSize; batch += stride) {
        const uint32_t queryStart = batch == 0U
            ? 0U : static_cast<uint32_t>(queryEnds.GetValue(batch - 1U));
        const uint32_t queryEnd =
            static_cast<uint32_t>(queryEnds.GetValue(batch));
        DataCopyPad(requestCounts[batch], zeros,
                    {1, static_cast<uint16_t>(sizeof(int32_t)), 0, 0});
        DataCopyPad(routeCounts[queryStart], zeros,
                    {1, static_cast<uint16_t>((queryEnd - queryStart) *
                                              sizeof(int32_t)), 0, 0});
    }
    LIMtpC8ServiceVec::SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
    return true;
}

#define LI_MTP_C8_COPY_TILING()                                                                                           \
    GET_TILING_DATA_WITH_STRUCT(HisparseFusedQuantLightningIndexerManageTilingData, tiling_data_in, tiling);                                      \
    const HisparseFusedQuantLightningIndexerManageTilingData *__restrict tiling_data = &tiling_data_in

#define INVOKE_LI_MTP_C8_TOPK(...)                                                                                        \
    do {                                                                                                               \
        __gm__ uint8_t *unionPair0 =                                                                                    \
            user + MtpC8Workspace::Pair0Offset(GetBlockNum(), tiling_data->n1Size);                                      \
        __gm__ uint8_t *unionPair1 =                                                                                    \
            user + MtpC8Workspace::Pair1Offset(GetBlockNum(), tiling_data->n1Size, tiling_data->bSize);                  \
        __gm__ uint8_t *scoreScratch =                                                                                  \
            user + MtpC8Workspace::ScoreOffset(GetBlockNum(), tiling_data->n1Size, tiling_data->bSize);                  \
        __gm__ uint8_t *thresholdScratch =                                                                              \
            user + MtpC8Workspace::ThresholdOffset(GetBlockNum(), tiling_data->n1Size, tiling_data->bSize,               \
                                                   tiling_data->tSize,                                                   \
                                                   tiling_data->cacheSlotsSize);                                         \
        __gm__ uint8_t *routeMissCounts =                                                                               \
            user + MtpC8Workspace::RouteCountOffset(GetBlockNum(), tiling_data->n1Size, tiling_data->bSize,              \
                                                    tiling_data->tSize,                                                  \
                                                    tiling_data->cacheSlotsSize);                                        \
        LIMtpC8Preload<LIType<__VA_ARGS__, int32_t, true, LI_LAYOUT::TND, LI_LAYOUT::PA_BSND>> op;                           \
        op.Init(query, key, weights, queryDequantScale, keyDequantScale, reqPoolEntries, cacheSlots,                   \
                actualSeqLengthsQuery, actualSeqLengthsKey,                                                           \
                offloadSeqLengthsKey, offloadStarts, offloadBitmap, requestState, blockTable,                          \
                cacheTokens,                                                                                          \
                topkSourceIds, topkSlots, unionPair0, unionPair1, scoreScratch, thresholdScratch, routeMissCounts,      \
                user, tiling_data, batchSize, totalQueries, &tPipe);                                                                             \
        op.Process();                                                                                                   \
        if ASCEND_IS_AIV {                                                                                              \
            SyncAll();                                                                                                  \
            if ((GetBlockIdx() & 1U) == 0U) {                                                                          \
                tPipe.Reset();                                                                                          \
                const uint32_t unionOwner = GetBlockIdx() / 2U;                                                        \
                const uint32_t unionOwners = GetBlockNum();                                                            \
                if (!FinalizeStandardCounts(requestState, actualSeqLengthsQuery, actualSeqLengthsKey, reqPoolEntries, missCount,                            \
                                            topkMissCounts, batchSize, totalQueries,                                      \
                                            unionOwner, unionOwners, tiling_data->s2Size, tiling_data->poolSize, &tPipe)) {                                         \
                    MtpC8Union::MtpC8MissUnion unionOp;                                                                     \
                    unionOp.Init(unionPair0, unionPair1, offloadSeqLengthsKey, actualSeqLengthsQuery,                 \
                                 actualSeqLengthsKey, requestState, offloadBitmap, offloadStarts,                      \
                                 cacheSlots, cacheTokens,                                                              \
                                 reqPoolEntries, scoreScratch, thresholdScratch, routeMissCounts,                      \
                                 missSrcIds,                                                                           \
                                 missDstSlots, missCount, topkSourceIds, topkSlots, topkMissCounts,                    \
                                 batchSize, totalQueries, tiling_data->s2Size,                         \
                                 tiling_data->poolSize,                                                                \
                                 tiling_data->cacheSlotsSize, tiling_data->kvBlockSize, &tPipe);                         \
                    unionOp.Process(unionOwner, unionOwners);                                                          \
                }                                                                                                       \
            }                                                                                                           \
        }                                                                                                               \
    } while (0)
