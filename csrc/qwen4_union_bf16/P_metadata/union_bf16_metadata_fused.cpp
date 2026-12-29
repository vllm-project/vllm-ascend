// SPDX-License-Identifier: Apache-2.0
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
    uint64_t tableRowStride, uint64_t tableColumnStride, GM_ADDR auxOutput) {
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
    TBuf<TPosition::VECCALC> encoderBuffer;
    pipe.InitBuffer(encoderBuffer, 12800); // total176800B <184KiB available UB
    // This64-word interleave index is disjoint from every reused SIMD arena.
    auto interleaveInit = encoderBuffer.Get<uint32_t>()[2464];
    for (uint32_t i = 0; i < 32; ++i) {
        interleaveInit.SetValue(2 * i, i * 4);
        interleaveInit.SetValue(2 * i + 1, (32 + i) * 4);
    }
    PipeBarrier<PIPE_ALL>();
    auto marker = markerBuffer.Get<int32_t>();
    auto rawRows = marker;
    // For a single sequence, sort by logical group. Otherwise retain the
    // physical-key path for shared-page deduplication across requests.
    const bool logical = requests == 1 && tableColumnStride == 1 &&
                         cacheColumns == tableColumns && cacheColumns != 0;
    // Keys and offsets reuse [0,32KiB). Keep one page map above both
    // until the compacted groups have been translated for the reader.
    auto tables = markerBuffer.Get<uint8_t>()[(logical ? 8192U : 4U * RowElements) * sizeof(int32_t)];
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
    GlobalTensor<uint64_t> outputAux;
    outputAux.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(auxOutput));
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
        // Pieces-only ABI: physical GM slot is reserved and NEVER written.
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
        // Four consecutive queries starting at 4g have one common partial
        // group g. Their three partial masks are 1, 3 and 7. The fourth
        // query has no partial group and can select g through the indexer.
        const bool compact4 = logical && queryCount == 4 && (visible[0] & 3U) == 1U &&
                              visible[1] == visible[0] + 1 && visible[2] == visible[0] + 2 &&
                              visible[3] == visible[0] + 3;
        // R5: Raw group rows live in markerBuffer until all four vector
        // reads complete. Store sort keys in entryBuffer, never alias a source
        // row with keys or temporary sort storage. No scalar tail stores here.
        const bool directKeys = compact4 && take[0] == MapWidth &&
                                groupColumnStride == 1 && visible[3] / 4 <= cacheColumns * 32;
        auto direct = entryPhysical.template ReinterpretCast<float>();
        if (directKeys) {
            for (uint32_t q = 0; q < 4; ++q) {
                const uint32_t dst = q * MapWidth;
                auto fk = direct[dst];
                Cast(fk, rawRows[q * RowElements], RoundMode::CAST_NONE, MapWidth);
                Duplicate(entryMask[dst], int32_t(15U << (4 * q)), MapWidth);
                PipeBarrier<PIPE_V>();
                CompareScalar(mapPred0, fk, 0.0F, CMPMODE::GE, MapWidth);
                CompareScalar(mapPred1, fk, float(visible[q] / 4), CMPMODE::LT, MapWidth);
                PipeBarrier<PIPE_V>();
                And(mapPred0.template ReinterpretCast<uint16_t>(), mapPred0.template ReinterpretCast<uint16_t>(),
                    mapPred1.template ReinterpretCast<uint16_t>(), MapWidth / 16);
                Muls(fk, fk, -1.0F, MapWidth);
                PipeBarrier<PIPE_V>();
                // All invalid keys sort into the sentinel suffix. The
                // later strict key change excludes every suffix member.
                Select(fk, mapPred0, fk, -8388608.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, MapWidth);
                PipeBarrier<PIPE_V>();
            }
        } else {
            const uint32_t entryCount = queryCount * QueryEntries;
            for (uint32_t q = 0; q < queryCount; ++q) {
                // R10: close previous query scalar stats/tail reads before SIMD scratch reuse.
                PipeBarrier<PIPE_ALL>();
                const uint32_t row = batch * 4 + q, destination = q * (compact4 ? 512U : QueryEntries);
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
                    if (logical) {
                        Cast(entryPhysical[destination], mapFloat, RoundMode::CAST_RINT, take[q]);
                        PipeBarrier<PIPE_V>();
                    } else {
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
                    }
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
                if (remainder && !compact4) {
                    const uint32_t column = complete / 32;
                    int64_t page;
                    if (tableColumnStride == 1 && column < cacheColumns) {
                        if (table64) page = tables[tableSlot[q] * tableBytes].template ReinterpretCast<int64_t>().GetValue(column);
                        else page = tables[tableSlot[q] * tableBytes].template ReinterpretCast<int32_t>().GetValue(column);
                    } else page = integer(tableInput, uint64_t(ownerIds[q]) * tableRowStride + uint64_t(column) * tableColumnStride, table64);
                    const uint32_t physical = uint32_t(page) * 32 + complete % 32;
                    entryPhysical.SetValue(destination + take[q], logical ? complete : physical);
                    entryMask.SetValue(destination + take[q], ((1U << remainder) - 1) << (q * 4));
                }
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
        const uint32_t sortLength = queryCount == 1 ? 1024 : (queryCount <= 3 || compact4) ? 2048 : 4096;
        if (directKeys) {
            Sort<float, true>(sorted, direct, entryMask.template ReinterpretCast<uint32_t>(), temporary, sortLength / 32);
        } else {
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
        }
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
            if (delta == 4) {
                // Each normally selected group occurs at most once per query.
                // Detect longer valid runs on the sorted data itself; duplicates
                // or unusual repeated selections take the unmodified full scan.
                auto valid = predicates[512];
                auto active = predicates[1024];
                auto survivors = temporary[MaxEntries].template ReinterpretCast<int32_t>();
                CompareScalar(valid, keys, -8388608.0F, CMPMODE::GT, sortLength);
                Cast(ordinal, entryPhysical, RoundMode::CAST_NONE, sortLength);
                PipeBarrier<PIPE_V>();
                CompareScalar(active, ordinal, 4.0F, CMPMODE::GE, sortLength);
                PipeBarrier<PIPE_V>();
                And(valid.template ReinterpretCast<uint16_t>(), valid.template ReinterpretCast<uint16_t>(),
                    active.template ReinterpretCast<uint16_t>(), sortLength / 16);
                PipeBarrier<PIPE_V>();
                And(valid.template ReinterpretCast<uint16_t>(), valid.template ReinterpretCast<uint16_t>(),
                    predicates.template ReinterpretCast<uint16_t>(), sortLength / 16);
                PipeBarrier<PIPE_V>();
                uint64_t survivorsCount = 0;
                GatherMask(survivors, entryPhysical, valid.template ReinterpretCast<uint32_t>(),
                    true, sortLength, GatherMaskParams(1, 1, 8, 1), survivorsCount);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
                if (survivorsCount == 0) break;
            }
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
        // A full 2048-entry block may contain no invalid suffix. Always
        // compare its last key with a separate sentinel, not with itself.
        if (compact4) {
            Duplicate(keys[2048], -8388608.0F, 8);
        } else {
            Mins(ordinal, ordinal, float(sortLength - 1), sortLength);
        }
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
        if (compact4) {
            const int32_t lastGroup = int32_t(visible[0] / 4);
            // All selected keys are <=lastGroup, so no insertion scan.
            if (total != 0 && packedPhysical.GetValue(total - 1) == lastGroup) {
                packedMasks.SetValue(total - 1, packedMasks.GetValue(total - 1) | 0x731);
            } else {
                packedPhysical.SetValue(total, lastGroup);
                packedMasks.SetValue(total, 0x731);
                ++total;
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        }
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
            // CreateVecIndex(encOrdinal) uses eight scalar writes to the
            // same UB region as intra. Finish vector consumption first.
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
        }
        if (total) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyExtParams copy{1, total * uint32_t(sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(outputMasks[uint64_t(batch) * 4096], packedMasks, copy);
        }
        // Raw metadata can contribute at most4*(512 selected +1 tail)=2052
        // entries. Sorted unique groups cannot exceed that bound. All active
        // SIMD domains are64-lane padded, independently of aux capacity4096.
        auto bitsFloat = encoderBuffer.Get<float>();
        auto encBytes = encoderBuffer.Get<uint8_t>();
        auto pred0 = encBytes[8448];
        auto pred1 = encBytes[8736];
        auto predEnd = encBytes[9024];
        auto predValid = encBytes[9312];
        auto enc32 = encoderBuffer.Get<uint32_t>();
        auto pair = enc32[2400];
        auto interleave = enc32[2464];
        auto sizes = enc32[2528];
        auto tileMinimum = encoderBuffer.Get<float>()[2600];
        auto expandedPatterns = enc32[2672];
        auto words = markerBuffer.Get<uint64_t>();
        auto low = markerBuffer.Get<uint32_t>()[8192];
        auto high = entryBuffer.Get<uint32_t>();
        auto encOrdinal = entryBuffer.Get<float>()[4096];
        auto starts = sortBuffer.Get<float>();
        auto shifted = sortBuffer.Get<float>()[4096];
        auto gatherOffsets = scanArena.template ReinterpretCast<uint32_t>();
        const uint32_t rounded = (total + 63) / 64 * 64;
        if (total) {
            // Before this point the existing V_S join completed compaction.
            // CreateVecIndex uses scalar seed lanes, then vector instructions.
            CreateVecIndex(encOrdinal, 0.0F, rounded);
            SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();
            CompareScalar(predValid, encOrdinal, float(total), CMPMODE::LT, rounded);
            PipeBarrier<PIPE_V>();
            auto high16 = high.template ReinterpretCast<uint16_t>();
            auto low16 = low.template ReinterpretCast<uint16_t>();
            auto mask16 = packedMasks.template ReinterpretCast<uint16_t>();
            ShiftRight(high16, mask16, uint16_t(4), 2 * rounded);
            PipeBarrier<PIPE_V>();
            Or(high16, high16, mask16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            ShiftRight(low16, high16, uint16_t(8), 2 * rounded);
            PipeBarrier<PIPE_V>();
            Or(high16, high16, low16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            Duplicate(low16, uint16_t(15), 2 * rounded);
            PipeBarrier<PIPE_V>();
            And(high16, high16, low16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(bitsFloat, high.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, rounded);
            Cast(low.template ReinterpretCast<float>(), packedPhysical, RoundMode::CAST_NONE, rounded);
            PipeBarrier<PIPE_V>();
            Select(bitsFloat, predValid, bitsFloat, 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, rounded);
            Select(low.template ReinterpretCast<float>(), predValid, low.template ReinterpretCast<float>(),
                   -8388608.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, rounded);
            PipeBarrier<PIPE_V>();
            // Continue only full-mask consecutive physical groups inside both
            // their128-token page and their32-group destination tile.
            Adds(shifted, encOrdinal, -1.0F, rounded);
            PipeBarrier<PIPE_V>();
            Maxs(shifted, shifted, 0.0F, rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(2), rounded);
            PipeBarrier<PIPE_V>();
            Gather(starts, low.template ReinterpretCast<float>(), gatherOffsets, 0, rounded);
            Gather(shifted, bitsFloat, gatherOffsets, 0, rounded);
            PipeBarrier<PIPE_V>();
            Adds(starts, starts, 1.0F, rounded);
            PipeBarrier<PIPE_V>();
            Compare(pred0, low.template ReinterpretCast<float>(), starts, CMPMODE::EQ, rounded);
            CompareScalar(pred1, bitsFloat, 15.0F, CMPMODE::EQ, rounded);
            PipeBarrier<PIPE_V>();
            And(pred0.template ReinterpretCast<uint16_t>(), pred0.template ReinterpretCast<uint16_t>(),
                pred1.template ReinterpretCast<uint16_t>(), rounded / 16);
            PipeBarrier<PIPE_V>();
            CompareScalar(pred1, shifted, 15.0F, CMPMODE::EQ, rounded);
            PipeBarrier<PIPE_V>();
            And(pred0.template ReinterpretCast<uint16_t>(), pred0.template ReinterpretCast<uint16_t>(),
                pred1.template ReinterpretCast<uint16_t>(), rounded / 16);
            Duplicate(high, uint32_t(31), rounded);
            PipeBarrier<PIPE_V>();
            And(gatherOffsets.template ReinterpretCast<uint16_t>(), packedPhysical.template ReinterpretCast<uint16_t>(), high16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(starts, gatherOffsets.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, rounded);
            PipeBarrier<PIPE_V>();
            CompareScalar(pred1, starts, 0.0F, CMPMODE::GT, rounded);
            PipeBarrier<PIPE_V>();
            And(pred0.template ReinterpretCast<uint16_t>(), pred0.template ReinterpretCast<uint16_t>(),
                pred1.template ReinterpretCast<uint16_t>(), rounded / 16);
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), encOrdinal, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            And(gatherOffsets.template ReinterpretCast<uint16_t>(), gatherOffsets.template ReinterpretCast<uint16_t>(), high16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(starts, gatherOffsets.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, rounded);
            PipeBarrier<PIPE_V>();
            CompareScalar(pred1, starts, 0.0F, CMPMODE::GT, rounded);
            PipeBarrier<PIPE_V>();
            And(pred0.template ReinterpretCast<uint16_t>(), pred0.template ReinterpretCast<uint16_t>(),
                pred1.template ReinterpretCast<uint16_t>(), rounded / 16);
            PipeBarrier<PIPE_V>();
            Not(pred0.template ReinterpretCast<uint16_t>(), pred0.template ReinterpretCast<uint16_t>(), rounded / 16);
            PipeBarrier<PIPE_V>();
            Select(starts, pred0, encOrdinal, 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, rounded);
            PipeBarrier<PIPE_V>();
            // Inclusive maximum of last32 candidates: every legal run has an
            // explicit tile-boundary start, so five doubling rounds suffice.
            for (uint32_t delta = 1; delta < 32; delta <<= 1) {
                Adds(shifted, encOrdinal, -float(delta), rounded);
                PipeBarrier<PIPE_V>();
                Maxs(shifted, shifted, 0.0F, rounded);
                PipeBarrier<PIPE_V>();
                Cast(gatherOffsets.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_RINT, rounded);
                PipeBarrier<PIPE_V>();
                ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(2), rounded);
                PipeBarrier<PIPE_V>();
                Gather(shifted, starts, gatherOffsets, 0, rounded);
                PipeBarrier<PIPE_V>();
                Max(starts, starts, shifted, rounded);
                PipeBarrier<PIPE_V>();
            }
            Adds(shifted, encOrdinal, 1.0F, rounded);
            PipeBarrier<PIPE_V>();
            Mins(shifted, shifted, float(rounded - 1), rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(2), rounded);
            PipeBarrier<PIPE_V>();
            Gather(shifted, starts, gatherOffsets, 0, rounded);
            PipeBarrier<PIPE_V>();
            Compare(predEnd, starts, shifted, CMPMODE::NE, rounded);
            CompareScalar(pred1, encOrdinal, float(total - 1), CMPMODE::EQ, rounded);
            PipeBarrier<PIPE_V>();
            Or(predEnd.template ReinterpretCast<uint16_t>(), predEnd.template ReinterpretCast<uint16_t>(),
               pred1.template ReinterpretCast<uint16_t>(), rounded / 16);
            PipeBarrier<PIPE_V>();
            And(predEnd.template ReinterpretCast<uint16_t>(), predEnd.template ReinterpretCast<uint16_t>(),
                predValid.template ReinterpretCast<uint16_t>(), rounded / 16);
            Sub(shifted, encOrdinal, starts, rounded);
            PipeBarrier<PIPE_V>();
            Adds(shifted, shifted, 1.0F, rounded);
            PipeBarrier<PIPE_V>();
            Cast(high.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_RINT, rounded);
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), starts, RoundMode::CAST_RINT, rounded);
            Duplicate(low, uint32_t(31), rounded);
            PipeBarrier<PIPE_V>();
            And(gatherOffsets.template ReinterpretCast<uint16_t>(), gatherOffsets.template ReinterpretCast<uint16_t>(), low16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(6), rounded);
            PipeBarrier<PIPE_V>();
            Or(high16, high16, gatherOffsets.template ReinterpretCast<uint16_t>(), 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), bitsFloat, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(11), rounded);
            PipeBarrier<PIPE_V>();
            Or(high16, high16, gatherOffsets.template ReinterpretCast<uint16_t>(), 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), encOrdinal, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            And(gatherOffsets.template ReinterpretCast<uint16_t>(), gatherOffsets.template ReinterpretCast<uint16_t>(), low16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(shifted, gatherOffsets.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, rounded);
            PipeBarrier<PIPE_V>();
            CompareScalar(pred1, shifted, 31.0F, CMPMODE::EQ, rounded);
            CompareScalar(pred0, encOrdinal, float(total - 1), CMPMODE::EQ, rounded);
            PipeBarrier<PIPE_V>();
            Or(pred1.template ReinterpretCast<uint16_t>(), pred1.template ReinterpretCast<uint16_t>(),
               pred0.template ReinterpretCast<uint16_t>(), rounded / 16);
            Duplicate(low.template ReinterpretCast<float>(), 32768.0F, rounded);
            PipeBarrier<PIPE_V>();
            Select(shifted, pred1, low.template ReinterpretCast<float>(), 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            Or(high16, high16, gatherOffsets.template ReinterpretCast<uint16_t>(), 2 * rounded);
            PipeBarrier<PIPE_V>();
            // Any partial/absent group makes CLEAR true for that tile. Invalid
            // padded bits were initialized to0, so tail tiles are included.
            WholeReduceMin(tileMinimum, bitsFloat, uint64_t(32), rounded / 32, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
            Muls(shifted, starts, 0.03125F, rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_FLOOR, rounded);
            PipeBarrier<PIPE_V>();
            ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(2), rounded);
            PipeBarrier<PIPE_V>();
            Gather(shifted, tileMinimum, gatherOffsets, 0, rounded);
            PipeBarrier<PIPE_V>();
            CompareScalar(pred1, shifted, 15.0F, CMPMODE::LT, rounded);
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), starts, RoundMode::CAST_RINT, rounded);
            Duplicate(low, uint32_t(31), rounded);
            PipeBarrier<PIPE_V>();
            And(gatherOffsets.template ReinterpretCast<uint16_t>(), gatherOffsets.template ReinterpretCast<uint16_t>(), low16, 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(shifted, gatherOffsets.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, rounded);
            PipeBarrier<PIPE_V>();
            CompareScalar(pred0, shifted, 0.0F, CMPMODE::EQ, rounded);
            PipeBarrier<PIPE_V>();
            And(pred1.template ReinterpretCast<uint16_t>(), pred1.template ReinterpretCast<uint16_t>(),
                pred0.template ReinterpretCast<uint16_t>(), rounded / 16);
            Duplicate(low.template ReinterpretCast<float>(), 65536.0F, rounded);
            PipeBarrier<PIPE_V>();
            Select(shifted, pred1, low.template ReinterpretCast<float>(), 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), shifted, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            Or(high16, high16, gatherOffsets.template ReinterpretCast<uint16_t>(), 2 * rounded);
            PipeBarrier<PIPE_V>();
            Cast(gatherOffsets.template ReinterpretCast<int32_t>(), starts, RoundMode::CAST_RINT, rounded);
            PipeBarrier<PIPE_V>();
            ShiftLeft(gatherOffsets, gatherOffsets, uint32_t(2), rounded);
            PipeBarrier<PIPE_V>();
            Gather(low, packedPhysical.template ReinterpretCast<uint32_t>(), gatherOffsets, 0, rounded);
            PipeBarrier<PIPE_V>();
            // Expand every32-group end predicate into its own aligned32B
            // pattern, avoiding unaligned bitmap reads and per-tile scalar IO.
            auto patternOffsets = starts.template ReinterpretCast<uint32_t>();
            SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
            CreateVecIndex(patternOffsets.template ReinterpretCast<int32_t>(), int32_t(0), 2112);
            SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();
            const uint32_t patternWords = rounded / 32 * 8;
            ShiftRight(patternOffsets, patternOffsets, uint32_t(3), patternWords);
            PipeBarrier<PIPE_V>();
            ShiftLeft(patternOffsets, patternOffsets, uint32_t(2), patternWords);
            PipeBarrier<PIPE_V>();
            Gather(expandedPatterns, predEnd.template ReinterpretCast<uint32_t>(), patternOffsets, 0, patternWords);
            PipeBarrier<PIPE_V>();
            for (uint32_t begin = 0; begin < total; begin += 32) {
                Duplicate(pair, uint32_t(0), 64);
                PipeBarrier<PIPE_V>();
                uint64_t lowCount = 0, highCount = 0;
                GatherMask(pair, low[begin], expandedPatterns[(begin / 32) * 8], true,
                           uint64_t(32), GatherMaskParams(1, 1, 8, 1), lowCount);
                GatherMask(pair[32], high[begin], expandedPatterns[(begin / 32) * 8], true,
                           uint64_t(32), GatherMaskParams(1, 1, 8, 1), highCount);
                PipeBarrier<PIPE_V>();
                Gather(words.template ReinterpretCast<uint32_t>()[begin * 2], pair, interleave, 0, 64);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(EVENT_ID1); WaitFlag<HardEvent::V_S>(EVENT_ID1);
                sizes.SetValue(begin / 32, (uint32_t(lowCount) + 3) / 4 * 4);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID1); WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
            for (uint32_t begin = 0; begin < total; begin += 32) {
                DataCopy(outputAux[uint64_t(batch) * 4096 + begin], words[begin], sizes.GetValue(begin / 32));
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

extern "C" __global__ __mix__(1, 2) void qwen4_union_metadata_pieces_only_r5(
    GM_ADDR groups, GM_ADDR positions, GM_ADDR owners, GM_ADDR lengths, GM_ADDR table,
    GM_ADDR physical, GM_ADDR masks, GM_ADDR counts,
    uint32_t flags, uint32_t rows, uint32_t requests, uint32_t numPages, uint32_t tableColumns, uint32_t cores,
    uint64_t groupRowStride, uint64_t groupColumnStride, uint64_t tableRowStride, uint64_t tableColumnStride, GM_ADDR auxOutput) {
    if constexpr (g_coreType == AscendC::AIV) {
        UnionMetaA3::run(groups, positions, owners, lengths, table, physical, masks, counts,
            flags, rows, requests, numPages, tableColumns, cores, groupRowStride, groupColumnStride, tableRowStride, tableColumnStride, auxOutput);
    }
}
