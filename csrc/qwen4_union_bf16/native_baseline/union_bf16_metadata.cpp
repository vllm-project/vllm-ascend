// SPDX-License-Identifier: Apache-2.0
// A3 adaptation of the supplied mark/compact Union metadata design.
// Banked physical keys preserve mixed-owner/shared-prefix deduplication.
// A3 uses deterministic scalar UB marking and vector GatherMask compaction;
// no A5-only Reg scatter, global atomics, CPU tensor work, or 4K sorting.
#include "kernel_operator.h"
using namespace AscendC;

namespace UnionMetaA3 {
constexpr uint32_t BankShift = 14, BankSize = 1U << BankShift, MaxBanks = 512;
constexpr uint32_t MaxEntries = 2080, RowElements = 1024, TableCacheColumns = 1024, Chunk = 1024;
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
    TBuf<TPosition::VECCALC> markerBuffer, entryBuffer, scanBuffer, countBuffer;
    pipe.InitBuffer(countBuffer, 32);
    auto localCount = countBuffer.Get<int32_t>();
    pipe.InitBuffer(markerBuffer, FastGroups * sizeof(int32_t));
    pipe.InitBuffer(entryBuffer, 2 * MaxEntries * sizeof(int32_t));
    pipe.InitBuffer(scanBuffer, 4 * Chunk * sizeof(int32_t) + Chunk / 8);
    auto marker = markerBuffer.Get<int32_t>();
    // Phase1 aliases: these inputs are dead before marker/link writes.
    auto rawRows = marker[BankSize];
    auto tables = markerBuffer.Get<uint8_t>()[BankSize * sizeof(int32_t) + 4 * RowElements * sizeof(int32_t)];
    auto entryPhysical = entryBuffer.Get<int32_t>();
    auto entryMask = entryPhysical[MaxEntries];
    // Fallback phase aliases, disjoint from its lower64KiB marker.
    auto entryNext = marker[BankSize];
    auto heads = marker[BankSize + MaxEntries];
    auto lowMinimum = heads[MaxBanks];
    auto lowMaximum = lowMinimum[MaxBanks];
    auto scanArena = scanBuffer.Get<int32_t>();
    // Phase1 SIMD scratch aliases the later scan arena; <11KiB of16.1KiB.
    auto mapGroup = scanArena;
    auto mapOffset = scanArena[MapWidth];
    auto mapPage = scanArena[2 * MapWidth];
    auto mapFloat = scanArena[3 * MapWidth].template ReinterpretCast<float>();
    auto mapRest = scanArena[4 * MapWidth];
    auto mapPred0 = scanArena[5 * MapWidth].template ReinterpretCast<uint8_t>();
    auto mapPred1 = mapPred0[64];
    auto mapReduce = scanArena[5 * MapWidth + 32].template ReinterpretCast<float>();
    auto mapStats = scanArena[5 * MapWidth + 48].template ReinterpretCast<float>();
    auto indices = scanArena;
    auto markerFloat = indices[Chunk].template ReinterpretCast<float>();
    auto packedIndices = indices[2 * Chunk];
    auto packedMasks = indices[3 * Chunk];
    auto predicate = indices[4 * Chunk].template ReinterpretCast<uint8_t>();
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
        const uint32_t entryCount = queryCount * QueryEntries;
        uint32_t minimumPhysical = UINT32_MAX, maximumPhysical = 0;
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
                Duplicate(mapFloat, -__builtin_inff(), MapWidth);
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
                Add(entryPhysical[destination], mapPage, mapRest, take[q]);
                PipeBarrier<PIPE_V>();
                Cast(mapFloat, entryPhysical[destination], RoundMode::CAST_NONE, take[q]);
                Duplicate(mapOffset.template ReinterpretCast<float>(), __builtin_inff(), MapWidth);
                Duplicate(mapRest.template ReinterpretCast<float>(), -__builtin_inff(), MapWidth);
                PipeBarrier<PIPE_V>();
                Select(mapOffset.template ReinterpretCast<float>(), mapPred0, mapFloat, __builtin_inff(),
                    SELMODE::VSEL_TENSOR_SCALAR_MODE, take[q]);
                Select(mapRest.template ReinterpretCast<float>(), mapPred0, mapFloat, -__builtin_inff(),
                    SELMODE::VSEL_TENSOR_SCALAR_MODE, take[q]);
                PipeBarrier<PIPE_V>();
                WholeReduceMin(mapReduce, mapOffset.template ReinterpretCast<float>(), uint64_t(64), 8, 1, 1, 8,
                    ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(mapReduce[8], mapRest.template ReinterpretCast<float>(), uint64_t(64), 8, 1, 1, 8,
                    ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                WholeReduceMin(mapStats, mapReduce, uint64_t(8), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                WholeReduceMax(mapStats[8], mapReduce[8], uint64_t(8), 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                Duplicate(mapGroup.template ReinterpretCast<float>(), float(15U << (q * 4)), take[q]);
                PipeBarrier<PIPE_V>();
                Select(mapGroup.template ReinterpretCast<float>(), mapPred0, mapGroup.template ReinterpretCast<float>(),
                    0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, take[q]);
                PipeBarrier<PIPE_V>();
                Cast(entryMask[destination], mapGroup.template ReinterpretCast<float>(), RoundMode::CAST_RINT, take[q]);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
                const float localMinimum = mapStats.GetValue(0);
                if (localMinimum < __builtin_inff()) {
                    const uint32_t lo = uint32_t(localMinimum), hi = uint32_t(mapStats.GetValue(8));
                    if (lo < minimumPhysical) minimumPhysical = lo;
                    if (hi > maximumPhysical) maximumPhysical = hi;
                }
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
                    entryPhysical.SetValue(destination + i, physical);
                    entryMask.SetValue(destination + i, 15U << (q * 4));
                    if (physical < minimumPhysical) minimumPhysical = physical;
                    if (physical > maximumPhysical) maximumPhysical = physical;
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
                entryPhysical.SetValue(destination + take[q], physical);
                entryMask.SetValue(destination + take[q], ((1U << remainder) - 1) << (q * 4));
                if (physical < minimumPhysical) minimumPhysical = physical;
                if (physical > maximumPhysical) maximumPhysical = physical;
            }
        }
        // All row/table input reads have completed; their alias region is reusable.
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        const uint32_t fastBase = minimumPhysical / 32 * 32;
        const bool rangeFast = minimumPhysical != UINT32_MAX && maximumPhysical - fastBase < FastGroups;
        if (!rangeFast) {
            Duplicate(heads, int32_t(-1), MaxBanks);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = 0; i < entryCount; ++i) {
                if (entryMask.GetValue(i) == 0) continue;
                const uint32_t physical = entryPhysical.GetValue(i);
                const uint32_t bank = physical >> BankShift, low = physical & (BankSize - 1);
                const int32_t oldHead = heads.GetValue(bank);
                entryNext.SetValue(i, oldHead); heads.SetValue(bank, i);
                if (oldHead < 0) { lowMinimum.SetValue(bank, low); lowMaximum.SetValue(bank, low); }
                else {
                    const uint32_t lo = lowMinimum.GetValue(bank), hi = lowMaximum.GetValue(bank);
                    if (low < lo) lowMinimum.SetValue(bank, low);
                    if (low > hi) lowMaximum.SetValue(bank, low);
                }
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
        uint32_t total = 0;
        const uint32_t activeBanks = rangeFast ? 1 : bankLimit;
        for (uint32_t bank = 0; bank < activeBanks; ++bank) {
            int32_t entry = rangeFast ? 0 : heads.GetValue(bank);
            if (entry < 0) continue;
            const uint32_t bankBase = rangeFast ? fastBase : (bank << BankShift);
            const uint32_t first = rangeFast ? 0 : uint32_t(lowMinimum.GetValue(bank)) / Chunk * Chunk;
            const uint32_t end = rangeFast ? (maximumPhysical - fastBase + Chunk) / Chunk * Chunk
                : (uint32_t(lowMaximum.GetValue(bank)) + Chunk) / Chunk * Chunk;
            Duplicate(marker[first], int32_t(0), end - first);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            if (rangeFast) {
                for (uint32_t i = 0; i < entryCount; ++i) {
                    const uint32_t bits = uint32_t(entryMask.GetValue(i));
                    if (!bits) continue;
                    const uint32_t low = uint32_t(entryPhysical.GetValue(i)) - bankBase;
                    marker.SetValue(low, uint32_t(marker.GetValue(low)) | bits);
                }
            } else while (entry >= 0) {
                const uint32_t low = uint32_t(entryPhysical.GetValue(entry)) & (BankSize - 1);
                const uint32_t bits = uint32_t(entryMask.GetValue(entry));
                marker.SetValue(low, uint32_t(marker.GetValue(low)) | bits);
                entry = entryNext.GetValue(entry);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            for (uint32_t begin = first; begin < end; begin += Chunk) {
                Cast(markerFloat, marker[begin], RoundMode::CAST_NONE, Chunk);
                CreateVecIndex(indices, int32_t(bankBase + begin), Chunk);
                PipeBarrier<PIPE_V>();
                CompareScalar(predicate, markerFloat, 0.0F, CMPMODE::GT, Chunk);
                Duplicate(packedIndices, int32_t(bankBase), Chunk);
                PipeBarrier<PIPE_V>();
                uint64_t compactCount = 0;
                GatherMask(packedIndices, indices, predicate.template ReinterpretCast<uint32_t>(), true,
                    Chunk, GatherMaskParams(1, 1, 8, 1), compactCount);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                if (compactCount > Chunk || total + compactCount > 2052) {
                    localCount.SetValue(0, -1);
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID1); WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
                    DataCopyExtParams countCopy{1, 4, 0, 0, 0};
                    DataCopyPad(outputCounts[batch], localCount, countCopy);
                    PipeBarrier<PIPE_ALL>();
                    return;
                }
                if (!compactCount) continue;
                // The index arena is dead until the next chunk; reuse it as byte offsets.
                Adds(indices, packedIndices, -int32_t(bankBase), compactCount);
                PipeBarrier<PIPE_V>();
                ShiftLeft(indices.template ReinterpretCast<uint32_t>(), indices.template ReinterpretCast<uint32_t>(),
                    uint32_t(2), compactCount);
                PipeBarrier<PIPE_V>();
                // Conservative correctness fence. Narrow only after exact matrix and A/B evidence.
                PipeBarrier<PIPE_ALL>();
                Gather(packedMasks, marker, indices.template ReinterpretCast<uint32_t>(), 0, compactCount);
                PipeBarrier<PIPE_ALL>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyExtParams copy{1, uint32_t(compactCount * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(outputPhysical[uint64_t(batch) * 4096 + total], packedIndices, copy);
                DataCopyPad(outputMasks[uint64_t(batch) * 4096 + total], packedMasks, copy);
                total += compactCount;
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }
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

extern "C" __global__ __mix__(1, 2) void qwen4_union_bf16_metadata_native(
    GM_ADDR groups, GM_ADDR positions, GM_ADDR owners, GM_ADDR lengths, GM_ADDR table,
    GM_ADDR physical, GM_ADDR masks, GM_ADDR counts,
    uint32_t flags, uint32_t rows, uint32_t requests, uint32_t numPages, uint32_t tableColumns, uint32_t cores,
    uint64_t groupRowStride, uint64_t groupColumnStride, uint64_t tableRowStride, uint64_t tableColumnStride) {
    if constexpr (g_coreType == AscendC::AIV) {
        UnionMetaA3::run(groups, positions, owners, lengths, table, physical, masks, counts,
            flags, rows, requests, numPages, tableColumns, cores, groupRowStride, groupColumnStride, tableRowStride, tableColumnStride);
    }
}
