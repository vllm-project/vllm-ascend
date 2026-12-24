/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hisparse_copy.h
 * \brief
 */

#ifndef HISPARSE_QUANT_SFA_COPY_H
#define HISPARSE_QUANT_SFA_COPY_H

#include "kernel_operator.h"
#include "hisparse_contract.h"
#include "hisparse_schedule.h"

namespace hisparse_detail {
using namespace AscendC;

__aicore__ inline int64_t RowOffsetInRequest(GlobalTensor<int32_t> &table, uint32_t width,
    uint32_t blocks, uint64_t tableRow, uint64_t pageStride, int32_t token,
    const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData &td, bool allowBlockZero = false, bool resident = false)
{
    if (token < 0) return -1;
    const auto row = static_cast<uint32_t>(token);
    const uint32_t page = row >> td.blockShift;
    if (page >= width) return -1;
    const int32_t block = table.GetValue(tableRow + page);
    if (resident && block == td.residentNullValue) return -1;
    return PackedRowOffset(block, blocks, pageStride, row & (td.baseParams.blockSize - 1), allowBlockZero || resident);
}

struct CopyRoute {
    uint32_t activeRequests = 0;
    uint32_t activeQueries = 0;
    bool copyAll = false;
    bool hasFirstFill = false;
};

// Read device metadata on each launch so replay can change the copy route.
__aicore__ inline CopyRoute GetCopyRoute(GM_ADDR copyCounts, GM_ADDR firstFill, GM_ADDR topkMissCounts,
    GM_ADDR ends, GM_ADDR keyLengths, const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData &td)
{
    GlobalTensor<int32_t> copies, fill, misses, queries, keys;
    copies.SetGlobalBuffer((__gm__ int32_t *)copyCounts);
    fill.SetGlobalBuffer((__gm__ int32_t *)firstFill);
    misses.SetGlobalBuffer((__gm__ int32_t *)topkMissCounts);
    queries.SetGlobalBuffer((__gm__ int32_t *)ends);
    keys.SetGlobalBuffer((__gm__ int32_t *)keyLengths);
    CopyRoute route;
    int32_t previous = 0;
    for (uint32_t b = 0; b < td.baseParams.batchSize; ++b) {
        const int32_t end = queries.GetValue(b);
        // Padding metadata and plan buffers may still contain data from a prior replay.
        if (IsQueryPadding(previous, end)) break;
        if (!IsValidQuerySegment(previous, end, td.baseParams.qSeqSize)) return {};
        const int32_t count = copies.GetValue(b);
        const int32_t flag = fill.GetValue(b);
        if (count < 0 || count > static_cast<int32_t>(COPY_CAPACITY) || (flag != 0 && flag != 1) ||
            keys.GetValue(b) < end - previous) return {};
        route.copyAll |= NeedsUnionCopy(count);
        route.hasFirstFill |= flag == 1 && count != 0;
        ++route.activeRequests;
        for (int32_t t = previous; t < end; ++t) {
            const int32_t miss = misses.GetValue(t);
            ASSERT(miss >= 0 && miss <= static_cast<int32_t>(TOPK_CAPACITY) && miss <= count);
        }
        previous = end;
    }
    route.activeQueries = static_cast<uint32_t>(previous);
    return route;
}

__aicore__ inline void UnionCopy(TPipe &pipe, GM_ADDR hbm, GM_ADDR dram,
    GM_ADDR hotTable, GM_ADDR sourceTable, GM_ADDR copySrcIds, GM_ADDR copyDstSlots,
    GM_ADDR copyCounts, GM_ADDR firstFill, bool copyAll,
    const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData &td)
{
    // Keep both event pairs. A3 queues several independent mapped Host reads per event.
#if defined(VLLM_HISPARSE_COPY_SFA_A3) && defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#define HISPARSE_A3_GROUPED_UNION
    constexpr uint32_t ROWS_PER_SLOT = 8;
#else
    constexpr uint32_t ROWS_PER_SLOT = 1;
#endif
    static_assert(2 * ROWS_PER_SLOT * ALIGNED_KV_ROW_BYTES <= 16 * 1024, "union staging exceeds 16 KiB");
    TBuf<TPosition::VECIN> storage;
    pipe.InitBuffer(storage, 2 * ROWS_PER_SLOT * ALIGNED_KV_ROW_BYTES);
    if ASCEND_IS_AIV {
        GlobalTensor<int8_t> hg, dg;
        GlobalTensor<int32_t> hot, source, sources, dests, sizes, fill;
        hg.SetGlobalBuffer((__gm__ int8_t *)hbm);
        dg.SetGlobalBuffer((__gm__ int8_t *)dram);
        hot.SetGlobalBuffer((__gm__ int32_t *)hotTable);
        source.SetGlobalBuffer((__gm__ int32_t *)sourceTable);
        sources.SetGlobalBuffer((__gm__ int32_t *)copySrcIds);
        dests.SetGlobalBuffer((__gm__ int32_t *)copyDstSlots);
        sizes.SetGlobalBuffer((__gm__ int32_t *)copyCounts);
        fill.SetGlobalBuffer((__gm__ int32_t *)firstFill);
        auto buffers = storage.Get<int8_t>();
        event_t readReady[2], writeDone[2];
        bool wrote[2] = {false, false};
        int64_t pendingDst[2 * ROWS_PER_SLOT];
        uint32_t issued = 0, finished = 0;
        for (uint32_t slot = 0; slot < 2; ++slot) {
            readReady[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE3>());
            writeDone[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());
        }
        const uint32_t lanes = td.singleCoreParams.usedCoreNum * 2;
#ifdef HISPARSE_A3_GROUPED_UNION
        // issued and finished count groups. Carry partial groups across requests.
        uint32_t lane = GetBlockIdx(), filled = 0;
        for (uint32_t b = 0; b < td.baseParams.batchSize; ++b) {
            if (!UsesCopyList(copyAll, fill.GetValue(b))) continue;
            const uint32_t n = sizes.GetValue(b);
            uint32_t i = lane;
            for (; i < n; i += lanes) {
                const uint64_t p = static_cast<uint64_t>(b) * COPY_CAPACITY + i;
                const auto so = RowOffsetInRequest(source, td.sourceWidth,
                    td.dramPhysicalBlocks, static_cast<uint64_t>(b) * td.sourceTableStride,
                    td.dramPageStride, sources.GetValue(p), td);
                const auto dest = RowOffsetInRequest(hot, td.hotWidth,
                    td.hbmPhysicalBlocks, static_cast<uint64_t>(b) * td.hotTableStride,
                    td.hbmPageStride, dests.GetValue(p), td, true);
                ASSERT(so >= 0 && dest >= 0);
                if (so < 0 || dest < 0) continue;
                const uint32_t slot = issued % 2;
                if (wrote[slot]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(writeDone[slot]);
                    wrote[slot] = false;
                }
                const uint32_t row = slot * ROWS_PER_SLOT + filled;
                auto buf = buffers[row * ALIGNED_KV_ROW_BYTES];
                DataCopyPad(buf, dg[so], DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0},
                    DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
                pendingDst[row] = dest;
                if (++filled != ROWS_PER_SLOT) continue;
                filled = 0;
                SetFlag<HardEvent::MTE2_MTE3>(readReady[slot]);
                ++issued;
                if (issued - finished == 2) {
                    const uint32_t out = finished % 2;
                    WaitFlag<HardEvent::MTE2_MTE3>(readReady[out]);
                    for (uint32_t r = 0; r < ROWS_PER_SLOT; ++r) {
                        const uint32_t src = out * ROWS_PER_SLOT + r;
                        DataCopyPad(hg[pendingDst[src]], buffers[src * ALIGNED_KV_ROW_BYTES],
                            DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0});
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(writeDone[out]);
                    wrote[out] = true;
                    ++finished;
                }
            }
            // The global stream continues at this lane's next row in the next
            // participating request, even when this request had no work here.
            lane = i - n;
        }
        if (filled != 0) {
            SetFlag<HardEvent::MTE2_MTE3>(readReady[issued % 2]);
            ++issued;
        }
        while (finished != issued) {
            const uint32_t out = finished % 2;
            WaitFlag<HardEvent::MTE2_MTE3>(readReady[out]);
            const uint32_t rows = filled != 0 && issued - finished == 1 ? filled : ROWS_PER_SLOT;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t src = out * ROWS_PER_SLOT + r;
                DataCopyPad(hg[pendingDst[src]], buffers[src * ALIGNED_KV_ROW_BYTES],
                    DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE3_MTE2>(writeDone[out]);
            wrote[out] = true;
            ++finished;
        }
#undef HISPARSE_A3_GROUPED_UNION
#else
        for (uint32_t b = 0; b < td.baseParams.batchSize; ++b) {
            if (!UsesCopyList(copyAll, fill.GetValue(b))) continue;
            const uint32_t n = sizes.GetValue(b);
            for (uint32_t i = GetBlockIdx(); i < n; i += lanes) {
                const uint64_t p = static_cast<uint64_t>(b) * COPY_CAPACITY + i;
                const auto so = RowOffsetInRequest(source, td.sourceWidth,
                    td.dramPhysicalBlocks, static_cast<uint64_t>(b) * td.sourceTableStride,
                    td.dramPageStride, sources.GetValue(p), td);
                const auto dest = RowOffsetInRequest(hot, td.hotWidth,
                    td.hbmPhysicalBlocks, static_cast<uint64_t>(b) * td.hotTableStride,
                    td.hbmPageStride, dests.GetValue(p), td, true);
                ASSERT(so >= 0 && dest >= 0);
                if (so < 0 || dest < 0) continue;
                const uint32_t slot = issued % 2;
                if (wrote[slot]) {
                    WaitFlag<HardEvent::MTE3_MTE2>(writeDone[slot]);
                    wrote[slot] = false;
                }
                auto buf = buffers[slot * ALIGNED_KV_ROW_BYTES];
                DataCopyPad(buf, dg[so], DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0},
                    DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
                pendingDst[slot] = dest;
                SetFlag<HardEvent::MTE2_MTE3>(readReady[slot]);
                ++issued;
                if (issued - finished == 2) {
                    const uint32_t out = finished % 2;
                    WaitFlag<HardEvent::MTE2_MTE3>(readReady[out]);
                    DataCopyPad(hg[pendingDst[out]], buffers[out * ALIGNED_KV_ROW_BYTES],
                        DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0});
                    SetFlag<HardEvent::MTE3_MTE2>(writeDone[out]);
                    wrote[out] = true;
                    ++finished;
                }
            }
        }
        while (finished < issued) {
            const uint32_t out = finished % 2;
            WaitFlag<HardEvent::MTE2_MTE3>(readReady[out]);
            DataCopyPad(hg[pendingDst[out]], buffers[out * ALIGNED_KV_ROW_BYTES],
                DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0});
            SetFlag<HardEvent::MTE3_MTE2>(writeDone[out]);
            wrote[out] = true;
            ++finished;
        }
#endif
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (wrote[slot]) WaitFlag<HardEvent::MTE3_MTE2>(writeDone[slot]);
            pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(readReady[slot]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(writeDone[slot]);
        }
    }
    SyncAll<false>();
}

} // namespace hisparse_detail

#endif
