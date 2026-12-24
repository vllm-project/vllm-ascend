/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Prepare the INT8 indexer metadata without updating persistent maps.
 */

#pragma once

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "qlih_constants.h"
#include "qlih_score.h"
#include "qlih_workspace.h"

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
    __gm__ uint8_t *firstFillAddr, __gm__ uint8_t *entriesAddr,
    __gm__ uint8_t *lengthAddr, __gm__ uint8_t *capacityAddr, __gm__ uint8_t *stateAddr,
    __gm__ uint8_t *offloadStartAddr, __gm__ uint8_t *offloadBitmapAddr,
    const QlihTilingData *tilingData, uint32_t batchSize, TPipe &pipe)
{
    GlobalTensor<int32_t> resident, hot, queryEnds, keyLengths, firstFill, entries;
    GlobalTensor<int32_t> lengths, capacities, states, offloadStarts;
    resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(residentAddr));
    hot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hotAddr));
    queryEnds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(queryEndsAddr));
    keyLengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(keyLengthsAddr));
    firstFill.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(firstFillAddr));
    entries.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(entriesAddr));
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
    const uint64_t bitmapStride = MtpC8Workspace::OffloadBitmapStride(tilingData->sourceCapacity, k);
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
        if (routes >= 1U && routes <= QlihArch22Config::MAX_ROUTES &&
            actual >= static_cast<int32_t>(routes) &&
            static_cast<uint32_t>(actual) <= tilingData->sourceCapacity &&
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
                    state = QlihArch22Config::REQUEST_STATE_NON_OFFLOAD;
                } else {
                    const auto hotBlocks = ScanBlocks(hot[uint64_t(batch) * tilingData->hotBlocks],
                        tilingData->hotBlocks, nullBlock, false, ids, columns, mask, matches,
                        offloadBitmap, bitmapTile);
                    const uint64_t budget = uint64_t(hotBlocks.count) * k;
                    const uint32_t maxTopk = routes * QlihArch22Config::TOPK;
                    if (hotBlocks.end == hotBlocks.count && length < budget &&
                        budget <= QlihArch22Config::MAX_CACHE_TOKENS) {
                        capacity = static_cast<uint32_t>(budget);
                        state = fill == 1 ? QlihArch22Config::REQUEST_STATE_MIXED_FIRST_FILL
                                          : QlihArch22Config::REQUEST_STATE_MIXED_STEADY;
                    } else if (hotBlocks.end == hotBlocks.count && length >= QlihArch22Config::TOPK &&
                        budget > 0U && budget <= length && budget <= QlihArch22Config::MAX_CACHE_TOKENS &&
                        (length <= maxTopk ? budget == length : budget >= maxTopk)) {
                        capacity = static_cast<uint32_t>(budget);
                        if (k >= QlihArch22Config::MIN_CONTIGUOUS_KV_BLOCK_SIZE &&
                            offloaded.end - offloaded.begin == offloaded.count &&
                            offloaded.end * k <= static_cast<uint32_t>(actual) - routes + 1U) {
                            offloadStart = offloaded.begin * k;
                            state = fill == 1 ? QlihArch22Config::REQUEST_STATE_FIRST_DECODE
                                              : QlihArch22Config::REQUEST_STATE_STEADY;
                        } else {
                            state = fill == 1 ? QlihArch22Config::REQUEST_STATE_MIXED_FIRST_FILL
                                              : QlihArch22Config::REQUEST_STATE_MIXED_STEADY;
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
