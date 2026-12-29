// SPDX-License-Identifier: Apache-2.0
#pragma once
// ISOLATED Decode logical-order experiment; ABI120 unchanged. No device proof.
// A3 adaptation of the supplied mark/compact Union metadata design.
// Banked physical keys preserve mixed-owner/shared-prefix deduplication.
// A3 uses deterministic scalar UB marking and vector GatherMask compaction;
// no A5-only Reg scatter, global atomics, CPU tensor work, or 4K sorting.
#include "kernel_operator.h"
using namespace AscendC;

namespace UnionMetaA3 {
constexpr uint32_t BankShift = 14, BankSize = 1U << BankShift, MaxBanks = 512;
constexpr uint32_t MaxEntries = 4096, RowElements = 1024, TableCacheColumns = 1024, Chunk = 1024;
constexpr uint32_t FastGroups = 32768, QueryEntries = 520, MapWidth = 512;

__aicore__ inline int64_t integer(GM_ADDR pointer, uint64_t index, bool wide) {
    if (wide) return reinterpret_cast<__gm__ int64_t*>(pointer)[index];
    return reinterpret_cast<__gm__ int32_t*>(pointer)[index];
}

__aicore__ inline void run(GM_ADDR groupsInput, GM_ADDR positionsInput, GM_ADDR ownersInput,
    GM_ADDR lengthsInput, GM_ADDR tableInput, GM_ADDR physicalOutput, GM_ADDR masksOutput,
    GM_ADDR countsOutput, uint32_t flags, uint32_t rows, uint32_t requests, uint32_t numPages,
    uint32_t tableColumns, uint32_t cores, uint64_t groupRowStride, uint64_t groupColumnStride,
    uint64_t tableRowStride, uint64_t tableColumnStride) {
    const bool position64 = flags & 1, owner64 = flags & 2, length64 = flags & 4, table64 = flags & 8;
    const uint32_t tableElementBytes = table64 ? 8 : 4;
    const uint32_t cacheColumns = tableColumns < TableCacheColumns ? tableColumns : TableCacheColumns;
    const uint32_t tableBytes = (cacheColumns * tableElementBytes + 31) / 32 * 32;
    TPipe pipe;
    // UB live set: map48KiB + entries32KiB + sorted64KiB + scan16.1KiB.
    // Sort and prefix scratch aliases begin only after input DMA/map is complete.
    TBuf<TPosition::VECCALC> markerBuffer, entryBuffer, scanBuffer, countBuffer, sortBuffer;
    pipe.InitBuffer(countBuffer, 32);
    auto localCount = countBuffer.Get<int32_t>();
    pipe.InitBuffer(markerBuffer, 48 * 1024);
    pipe.InitBuffer(entryBuffer, 2 * MaxEntries * sizeof(int32_t));
    pipe.InitBuffer(scanBuffer, 4 * Chunk * sizeof(int32_t) + Chunk / 8);
    pipe.InitBuffer(sortBuffer, 4 * MaxEntries * sizeof(float));
    auto marker = markerBuffer.Get<int32_t>();
    auto rawRows = marker;
    // Logical final mapping outlives sort offsets at marker[4096..8191].
    const bool logicalPossible = rows >= 1 && rows <= 4 && requests == 1 && tableColumnStride == 1 && cacheColumns == tableColumns && cacheColumns != 0;
    auto tables = markerBuffer.Get<uint8_t>()[logicalPossible ? 32768 : 16384];
    auto entryPhysical = entryBuffer.Get<int32_t>();
    auto entryMask = entryPhysical[MaxEntries];
    auto scanArena = scanBuffer.Get<int32_t>();
    auto mapGroup = scanArena;
    auto mapOffset = scanArena[MapWidth];
    auto mapPage = scanArena[2 * MapWidth];
    auto mapFloat = scanArena[3 * MapWidth].template ReinterpretCast<float>();
    auto mapRest = scanArena[4 * MapWidth];
    auto mapPred0 = scanArena[5 * MapWidth].template ReinterpretCast<uint8_t>();
    auto mapPred1 = mapPred0[64];
    auto mapReduce = scanArena[5 * MapWidth + 32].template ReinterpretCast<float>();
    auto mapStats = scanArena[5 * MapWidth + 48].template ReinterpretCast<float>();
    GlobalTensor<int32_t> rawGroups, outputPhysical, outputMasks, outputCounts, table32;
    GlobalTensor<int64_t> tableWide;
    rawGroups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groupsInput));
    table32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tableInput));
    tableWide.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tableInput));
    outputPhysical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(physicalOutput));
    outputMasks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(masksOutput));
    outputCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countsOutput));
    DataCopyPadExtParams<int32_t> padding32{false, 0, 0, 0};
    DataCopyPadExtParams<int64_t> padding64{false, 0, 0, 0};
    const uint32_t batches = (rows + 3) / 4;
    const uint32_t bankLimit = (numPages * 32 + BankSize - 1) / BankSize;
    for (uint32_t batch = GetBlockIdx(); batch < batches; batch += cores * 2) {
        Duplicate(scanArena, int32_t(0), 4096);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outputMasks[uint64_t(batch) * 4096], scanArena, 4096);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate(scanArena, int32_t(-1), 4096);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outputPhysical[uint64_t(batch) * 4096], scanArena, 4096);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate(entryMask, int32_t(0), MaxEntries);
        Duplicate(entryPhysical, int32_t(0), MaxEntries);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        int64_t ownerIds[4];
        uint32_t visible[4], take[4], tableSlot[4];
        const uint32_t queryCount = rows - batch * 4 < 4 ? rows - batch * 4 : 4;
        for (uint32_t q = 0; q < queryCount; ++q) {
            const uint32_t row = batch * 4 + q;
            int64_t owner = integer(ownersInput, row, owner64);
            if (owner < 0) owner += requests;
            ownerIds[q] = owner;
            int64_t position = integer(positionsInput, row, position64);
            int64_t length = integer(lengthsInput, owner, length64);
            int64_t span = position + 1 < length ? position + 1 : length;
            visible[q] = span > 0 ? uint32_t(span) : 0;
            take[q] = visible[q] / 4 < 512 ? visible[q] / 4 : 512;
            tableSlot[q] = q;
            for (uint32_t old = 0; old < q; ++old) {
                if (ownerIds[old] == owner) { tableSlot[q] = tableSlot[old]; break; }
            }
            if (tableSlot[q] == q && tableColumnStride == 1 && cacheColumns) {
                DataCopyExtParams copy{1, cacheColumns * tableElementBytes, 0, 0, 0};
                if (table64) DataCopyPad(tables[q * tableBytes].template ReinterpretCast<int64_t>(),
                    tableWide[uint64_t(owner) * tableRowStride], copy, padding64);
                else DataCopyPad(tables[q * tableBytes].template ReinterpretCast<int32_t>(),
                    table32[uint64_t(owner) * tableRowStride], copy, padding32);
            }
            if (take[q] && groupColumnStride <= 2) {
                const uint32_t elements = (take[q] - 1) * groupColumnStride + 1;
                DataCopyExtParams copy{1, uint32_t(elements * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(rawRows[q * RowElements], rawGroups[uint64_t(row) * groupRowStride], copy, padding32);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1); WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        bool logical = logicalPossible;
        if (logical) {
            uint32_t maxVisible = 0;
            for (uint32_t q = 0; q < queryCount; ++q) if (visible[q] > maxVisible) maxVisible = visible[q];
            const uint32_t live = (maxVisible + 127) / 128;
            if (live > cacheColumns) logical = false;
            else if (live > 1) {
                // Only LIVE prefix pages, never all545 padded capacity columns.
                // preKeys occupies scan scratch; rawRows and the cached table remain intact.
                const uint32_t checkLength = (live + 31) / 32 * 32;
                auto preKeys = scanArena.template ReinterpretCast<float>();
                auto preSorted = sortBuffer.Get<float>();
                auto preTemporary = preSorted[2 * MaxEntries];
                Duplicate(preKeys, -8388608.0F, checkLength);
                CreateVecIndex(entryMask, int32_t(0), checkLength);
                PipeBarrier<PIPE_V>();
                ShiftLeft(entryMask.template ReinterpretCast<uint32_t>(), entryMask.template ReinterpretCast<uint32_t>(), uint32_t(table64 ? 3 : 2), checkLength);
                PipeBarrier<PIPE_V>();
                Gather(entryPhysical, tables.template ReinterpretCast<int32_t>(), entryMask.template ReinterpretCast<uint32_t>(), 0, live);
                PipeBarrier<PIPE_V>();
                Cast(preKeys, entryPhysical, RoundMode::CAST_NONE, live);
                PipeBarrier<PIPE_V>();
                Muls(preKeys, preKeys, -1.0F, live);
                PipeBarrier<PIPE_V>();
                Sort<float, true>(preSorted, preKeys, entryMask.template ReinterpretCast<uint32_t>(), preTemporary, checkLength / 32);
                PipeBarrier<PIPE_V>();
                Extract(preKeys, entryMask.template ReinterpretCast<uint32_t>(), preSorted, checkLength / 32);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
                float previous = preKeys.GetValue(0);
                for (uint32_t i = 1; i < live; ++i) {
                    const float page = preKeys.GetValue(i);
                    if (page == previous) logical = false;
                    previous = page;
                }
                // All preflight vector/scalar readers finish before arena reuse.
                PipeBarrier<PIPE_ALL>();
                Duplicate(entryPhysical, int32_t(0), MaxEntries);
                Duplicate(entryMask, int32_t(0), MaxEntries);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
            }
        }
        const uint32_t entryCount = queryCount * QueryEntries;
        for (uint32_t q = 0; q < queryCount; ++q) {
            // R10: close previous query scalar stats/tail reads before SIMD scratch reuse.
            PipeBarrier<PIPE_ALL>();
            const uint32_t row = batch * 4 + q, destination = q * QueryEntries;
            const uint32_t complete = visible[q] / 4, remainder = visible[q] % 4;
            const bool vectorMap = tableColumnStride == 1 && (groupColumnStride == 1 || groupColumnStride == 2)
                && complete <= cacheColumns * 32;
            if (vectorMap && take[q]) {
                CreateVecIndex(mapOffset, int32_t(0), MapWidth);
                PipeBarrier<PIPE_V>();
                ShiftLeft(mapOffset.template ReinterpretCast<uint32_t>(), mapOffset.template ReinterpretCast<uint32_t>(),
                    uint32_t(groupColumnStride == 2 ? 3 : 2), take[q]);
                PipeBarrier<PIPE_V>();
                Gather(mapGroup, rawRows[q * RowElements], mapOffset.template ReinterpretCast<uint32_t>(), 0, take[q]);
                PipeBarrier<PIPE_V>();
                // A3 Vcmpvs count API uses whole64-lane repeats. Initialize the
                // complete512-lane predicate domain; unused lanes are invalid.
                Duplicate(mapFloat, -8388608.0F, MapWidth);
                PipeBarrier<PIPE_V>();
                Cast(mapFloat, mapGroup, RoundMode::CAST_NONE, take[q]);
                PipeBarrier<PIPE_V>();
                CompareScalar(mapPred0, mapFloat, 0.0F, CMPMODE::GE, MapWidth);
                PipeBarrier<PIPE_V>();
                CompareScalar(mapPred1, mapFloat, float(complete), CMPMODE::LT, MapWidth);
                PipeBarrier<PIPE_V>();
                And(mapPred0.template ReinterpretCast<uint16_t>(), mapPred0.template ReinterpretCast<uint16_t>(),
                    mapPred1.template ReinterpretCast<uint16_t>(), 32);
                Maxs(mapFloat, mapFloat, 0.0F, take[q]);
                PipeBarrier<PIPE_V>();
                Mins(mapFloat, mapFloat, float(complete - 1), take[q]);
                PipeBarrier<PIPE_V>();
                Cast(mapGroup, mapFloat, RoundMode::CAST_RINT, take[q]);
                PipeBarrier<PIPE_V>();
                ShiftRight(mapOffset.template ReinterpretCast<uint32_t>(), mapGroup.template ReinterpretCast<uint32_t>(),
                    uint32_t(5), take[q]);
                PipeBarrier<PIPE_V>();
                ShiftLeft(mapRest.template ReinterpretCast<uint32_t>(), mapOffset.template ReinterpretCast<uint32_t>(),
                    uint32_t(5), take[q]);
                PipeBarrier<PIPE_V>();
                Sub(mapRest, mapGroup, mapRest, take[q]);
                ShiftLeft(mapOffset.template ReinterpretCast<uint32_t>(), mapOffset.template ReinterpretCast<uint32_t>(),
                    uint32_t(table64 ? 3 : 2), take[q]);
                PipeBarrier<PIPE_V>();
                // Valid page IDs fit18 bits: the low32 bits of int64 are exact.
                Gather(mapPage, tables[tableSlot[q] * tableBytes].template ReinterpretCast<int32_t>(),
                    mapOffset.template ReinterpretCast<uint32_t>(), 0, take[q]);
                PipeBarrier<PIPE_V>();
                ShiftLeft(mapPage.template ReinterpretCast<uint32_t>(), mapPage.template ReinterpretCast<uint32_t>(),
                    uint32_t(5), take[q]);
                PipeBarrier<PIPE_V>();
                if (logical) Adds(entryPhysical[destination], mapGroup, int32_t(0), take[q]);
                else Add(entryPhysical[destination], mapPage, mapRest, take[q]);
                PipeBarrier<PIPE_V>();
                Cast(mapFloat, entryPhysical[destination], RoundMode::CAST_NONE, take[q]);
                Duplicate(mapGroup.template ReinterpretCast<float>(), float(15U << (q * 4)), take[q]);
                PipeBarrier<PIPE_V>();
                Select(mapGroup.template ReinterpretCast<float>(), mapPred0, mapGroup.template ReinterpretCast<float>(),
                    0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, take[q]);
                PipeBarrier<PIPE_V>();
                Cast(entryMask[destination], mapGroup.template ReinterpretCast<float>(), RoundMode::CAST_RINT, take[q]);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
            } else if (!vectorMap) {
                for (uint32_t i = 0; i < take[q]; ++i) {
                    const int32_t group = groupColumnStride <= 2
                        ? rawRows.GetValue(q * RowElements + i * groupColumnStride)
                        : rawGroups.GetValue(uint64_t(row) * groupRowStride + uint64_t(i) * groupColumnStride);
                    if (group < 0 || uint32_t(group) >= complete) continue;
                    const uint32_t column = uint32_t(group) / 32;
                    int64_t page;
                    if (tableColumnStride == 1 && column < cacheColumns) {
                        if (table64) page = tables[tableSlot[q] * tableBytes].template ReinterpretCast<int64_t>().GetValue(column);
                        else page = tables[tableSlot[q] * tableBytes].template ReinterpretCast<int32_t>().GetValue(column);
                    } else page = integer(tableInput, uint64_t(ownerIds[q]) * tableRowStride + uint64_t(column) * tableColumnStride, table64);
                    const uint32_t physical = uint32_t(page) * 32 + uint32_t(group) % 32;
                    entryPhysical.SetValue(destination + i, logical ? group : physical);
                    entryMask.SetValue(destination + i, 15U << (q * 4));
                }
            }
            // R10: conservative scalar/vector ownership boundary before the tail slot.
            PipeBarrier<PIPE_ALL>();
            // The vector writes have completed before the possibly unaligned tail slot.
            if (remainder) {
                const uint32_t column = complete / 32;
                int64_t page;
                if (tableColumnStride == 1 && column < cacheColumns) {
                    if (table64) page = tables[tableSlot[q] * tableBytes].template ReinterpretCast<int64_t>().GetValue(column);
                    else page = tables[tableSlot[q] * tableBytes].template ReinterpretCast<int32_t>().GetValue(column);
                } else page = integer(tableInput, uint64_t(ownerIds[q]) * tableRowStride + uint64_t(column) * tableColumnStride, table64);
                const uint32_t physical = uint32_t(page) * 32 + complete % 32;
                entryPhysical.SetValue(destination + take[q], logical ? int32_t(complete) : int32_t(physical));
                entryMask.SetValue(destination + take[q], ((1U << remainder) - 1) << (q * 4));
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        // Exact A3 public basic Sort32/MrgSort path. Negative integral keys turn
        // descending sort into ascending physical order. All keys are <2^23,
        // hence BF16 cache precision does not enter metadata comparisons.
        PipeBarrier<PIPE_ALL>();
        auto keys = markerBuffer.Get<float>();
        auto offsets = marker[MaxEntries];
        auto sorted = sortBuffer.Get<float>();
        auto temporary = sorted[2 * MaxEntries];
        auto predicates = scanArena.template ReinterpretCast<uint8_t>();
        const uint32_t sortLength = queryCount == 1 ? 1024 : queryCount <= 3 ? 2048 : 4096;
        Cast(keys, entryPhysical, RoundMode::CAST_NONE, sortLength);
        PipeBarrier<PIPE_V>();
        Muls(keys, keys, -1.0F, sortLength);
        Cast(temporary, entryMask, RoundMode::CAST_NONE, sortLength);
        PipeBarrier<PIPE_V>();
        CompareScalar(predicates, temporary, 0.0F, CMPMODE::GT, sortLength);
        PipeBarrier<PIPE_V>();
        Select(keys, predicates, keys, -8388608.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, sortLength);
        PipeBarrier<PIPE_V>();
        Sort<float, true>(sorted, keys, entryMask.template ReinterpretCast<uint32_t>(), temporary, sortLength / 32);
        PipeBarrier<PIPE_V>();
        Extract(keys, entryMask.template ReinterpretCast<uint32_t>(), sorted, sortLength / 32);
        PipeBarrier<PIPE_V>();
        // Parallel exact segmented inclusive OR. Prefix doubling replaces the
        // scalar marker read/modify/write and fragmentation-dependent bank scans.
        // Or is applied to both uint16 halves, preserving all 32 index bits.
        auto shiftedKeys = sorted;
        auto shiftedMask = sorted[MaxEntries].template ReinterpretCast<int32_t>();
        auto ordinal = temporary;
        // The installed2201 CreateVecIndex writes its first eight lanes through
        // scalar SetValue. Never regenerate it over vector-owned offset scratch.
        // Mapping physical entries are dead until final key conversion.
        PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
        CreateVecIndex(entryPhysical, int32_t(0), sortLength);
        PipeBarrier<PIPE_V>();
        for (uint32_t delta = 1; delta < sortLength; delta <<= 1) {
            Cast(ordinal, entryPhysical, RoundMode::CAST_NONE, sortLength);
            PipeBarrier<PIPE_V>();
            Adds(ordinal, ordinal, -float(delta), sortLength);
            PipeBarrier<PIPE_V>();
            Maxs(ordinal, ordinal, 0.0F, sortLength);
            PipeBarrier<PIPE_V>();
            Cast(offsets, ordinal, RoundMode::CAST_RINT, sortLength);
            PipeBarrier<PIPE_V>();
            ShiftLeft(offsets.template ReinterpretCast<uint32_t>(), offsets.template ReinterpretCast<uint32_t>(), uint32_t(2), sortLength);
            PipeBarrier<PIPE_V>();
            Gather(shiftedKeys, keys, offsets.template ReinterpretCast<uint32_t>(), 0, sortLength);
            Gather(shiftedMask, entryMask, offsets.template ReinterpretCast<uint32_t>(), 0, sortLength);
            PipeBarrier<PIPE_V>();
            Compare(predicates, keys, shiftedKeys, CMPMODE::EQ, sortLength);
            PipeBarrier<PIPE_V>();
            Cast(ordinal, shiftedMask, RoundMode::CAST_NONE, sortLength);
            PipeBarrier<PIPE_V>();
            Select(ordinal, predicates, ordinal, 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, sortLength);
            PipeBarrier<PIPE_V>();
            Cast(shiftedMask, ordinal, RoundMode::CAST_RINT, sortLength);
            PipeBarrier<PIPE_V>();
            Or(entryMask.template ReinterpretCast<uint16_t>(), entryMask.template ReinterpretCast<uint16_t>(),
                shiftedMask.template ReinterpretCast<uint16_t>(), 2 * sortLength);
            PipeBarrier<PIPE_V>();
        }
        // Only the last member carries the complete segment OR. Invalid -inf
        // suffix is one equal-key segment and is excluded without special cases.
        Cast(ordinal, entryPhysical, RoundMode::CAST_NONE, sortLength);
        PipeBarrier<PIPE_V>();
        Adds(ordinal, ordinal, 1.0F, sortLength);
        PipeBarrier<PIPE_V>();
        Mins(ordinal, ordinal, float(sortLength - 1), sortLength);
        PipeBarrier<PIPE_V>();
        Cast(offsets, ordinal, RoundMode::CAST_RINT, sortLength);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsets.template ReinterpretCast<uint32_t>(), offsets.template ReinterpretCast<uint32_t>(), uint32_t(2), sortLength);
        PipeBarrier<PIPE_V>();
        Gather(shiftedKeys, keys, offsets.template ReinterpretCast<uint32_t>(), 0, sortLength);
        PipeBarrier<PIPE_V>();
        Compare(predicates, keys, shiftedKeys, CMPMODE::NE, sortLength);
        PipeBarrier<PIPE_V>();
        Muls(keys, keys, -1.0F, sortLength);
        PipeBarrier<PIPE_V>();
        Cast(entryPhysical, keys, RoundMode::CAST_RINT, sortLength);
        PipeBarrier<PIPE_V>();
        auto packedPhysical = temporary.template ReinterpretCast<int32_t>();
        auto packedMasks = temporary[MaxEntries].template ReinterpretCast<int32_t>();
        uint64_t compactCount = 0, maskCount = 0;
        GatherMask(packedPhysical, entryPhysical, predicates.template ReinterpretCast<uint32_t>(), true,
            sortLength, GatherMaskParams(1, 1, 8, 1), compactCount);
        GatherMask(packedMasks, entryMask, predicates.template ReinterpretCast<uint32_t>(), true,
            sortLength, GatherMaskParams(1, 1, 8, 1), maskCount);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint32_t total = uint32_t(compactCount);
        if (logical && total) {
            // Restore the physical group ID only AFTER sort and dedup. Dst
            // order stays stable when prefix-cache page IDs are recycled.
            // entryBuffer and scanBuffer have no live values at this point.
            auto pageOffset = entryBuffer.Get<uint32_t>();
            auto intra = pageOffset[MaxEntries];
            auto pageNo = scanBuffer.Get<uint32_t>();
            auto ids = packedPhysical.template ReinterpretCast<uint32_t>();
            PipeBarrier<PIPE_V>();
            ShiftRight(pageOffset, ids, uint32_t(5), total);
            PipeBarrier<PIPE_V>();
            ShiftLeft(intra, pageOffset, uint32_t(5), total);
            PipeBarrier<PIPE_V>();
            Sub(intra.template ReinterpretCast<int32_t>(), packedPhysical,
                intra.template ReinterpretCast<int32_t>(), total);
            ShiftLeft(pageOffset, pageOffset, uint32_t(table64 ? 3 : 2), total);
            PipeBarrier<PIPE_V>();
            Gather(pageNo.template ReinterpretCast<int32_t>(),
                   tables.template ReinterpretCast<int32_t>(), pageOffset, 0, total);
            PipeBarrier<PIPE_V>();
            ShiftLeft(pageNo, pageNo, uint32_t(5), total);
            PipeBarrier<PIPE_V>();
            Add(packedPhysical, pageNo.template ReinterpretCast<int32_t>(),
                intra.template ReinterpretCast<int32_t>(), total);
            PipeBarrier<PIPE_V>();
            // Finish vector consumption before MTE3 and next batch.
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }

        if (total) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams copy{1, total * uint32_t(sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(outputPhysical[uint64_t(batch) * 4096], packedPhysical, copy);
            DataCopyPad(outputMasks[uint64_t(batch) * 4096], packedMasks, copy);
        }
        // Scalar GM SetValue shares a cache line across AIVs. Byte-exact MTE3
        // output avoids cached scalar stores to neighboring counts.
        localCount.SetValue(0, total);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID1); WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
        DataCopyExtParams countCopy{1, 4, 0, 0, 0};
        DataCopyPad(outputCounts[batch], localCount, countCopy);
        PipeBarrier<PIPE_ALL>();
    }
}
}  // namespace UnionMetaA3
