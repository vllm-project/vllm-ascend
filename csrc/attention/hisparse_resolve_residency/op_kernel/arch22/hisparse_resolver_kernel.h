// SPDX-License-Identifier: Apache-2.0
// arch22 implementation of the Core HiSparse request-union ABI. Like the A5
// resolver, one request leader owns all state mutations for its query group.
// Use UB hash/tag storage and explicit scalar/MTE ordering, not A5 SIMT APIs.
//
// Migrated from the former standalone csrc/hisparse directory: the kernels are
// now compiled as standard aclnn ops (op_host + op_kernel). The entry points
// live in the op_kernel .cpp files; this header only carries the shared
// Resolver implementation. The adapter accumulates per-request counts
// using INT64 tensor operations to preserve carry between counter words.
#pragma once

#include "kernel_operator.h"
#include <cstdint>

#include "../resolver_scratch.h"

struct HiSparseArch22Descriptor {
    uint64_t pointers[19];
    uint64_t geometry[25];
};

namespace {
using namespace AscendC;
using namespace vllm_ascend::hisparse;
constexpr int32_t kMissKey = int32_t(0x80000000U);
constexpr int32_t kHostMask = 0x7FFFFFFF;
constexpr int32_t kTile = int32_t(kResolverArch22Tile);
constexpr int32_t kMaxResidentColumns = int32_t(kResolverArch22MaxResidentColumns);
constexpr int32_t kTagBatch = 32;
constexpr uint64_t kResidentNullBlockFp32Limit = 1ULL << 24;


template <typename T>
__aicore__ inline T Read(uint64_t address, int64_t index = 0)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return tensor.GetValue(index);
}

template <HardEvent event>
__aicore__ inline void Sync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline void Store(uint64_t address, int64_t offset, LocalTensor<T> data, uint32_t count)
{
    if (!address || !count) return;
    GlobalTensor<T> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    Sync<HardEvent::S_MTE3>();
    DataCopyPad(destination[offset], data, DataCopyExtParams{1, count * uint32_t(sizeof(T)), 0, 0, 0});
    // Scratch is reused immediately, including for sub-32-byte count writes.
    Sync<HardEvent::MTE3_S>();
}

class Resolver {
public:
    __aicore__ inline Resolver(const HiSparseArch22Descriptor &descriptor, TPipe &pipe) : d(descriptor)
    {
        rows = d.geometry[0];
        topk = d.geometry[1];
        hot = d.geometry[2];
        hashSize = d.geometry[22];
        permWords = int32_t(resolver_arch22_perm_words(uint64_t(hot)));
        orderWords = int32_t(resolver_arch22_order_words(uint64_t(hot)));
        valuesBytes = int32_t(resolver_arch22_values_bytes(uint64_t(hot), uint64_t(hashSize)));
        pipe.InitBuffer(keysBuffer, uint32_t(resolver_arch22_align(uint64_t(hashSize) * sizeof(int32_t))));
        pipe.InitBuffer(valuesBuffer, uint32_t(valuesBytes));
        pipe.InitBuffer(orderBuffer, uint32_t(resolver_arch22_order_bytes(uint64_t(hot))));
        pipe.InitBuffer(ioBuffer, 2 * kTile * sizeof(int32_t));
        keys = keysBuffer.Get<int32_t>();
        values = valuesBuffer.Get<int16_t>();
        order = orderBuffer.Get<int32_t>();
        io = ioBuffer.Get<int32_t>();
    }

    __aicore__ inline int32_t Request(int32_t row) const
    {
        return d.pointers[1] ? Read<int32_t>(d.pointers[1], row) : row;
    }

    // Page tables repeat one entry across geometry[10]/[14] consecutive
    // tokens and the block table across geometry[16] slots, so the last
    // valid entry is cached to drop the dependent GM scalar loads that
    // dominate the fallback path. No in-kernel writer mutates these tables,
    // and request/state stay fixed for the whole group, so the cache is
    // stable between resets at construction time.
    __aicore__ inline void Translate(int32_t token, int32_t &host, int32_t &device)
    {
        host = token;
        device = -1;
        if (d.pointers[3]) {
            const uint64_t reqTable = d.pointers[3];
            const uint64_t stateTable = d.pointers[4];
            const int64_t reqStride = d.geometry[9];
            const int64_t stateStride = d.geometry[13];
            const int32_t tokenSpan = d.geometry[10];
            const int32_t residentSpan = d.geometry[14];
            int32_t col = token >= 0 ? token / tokenSpan : -1;
            bool valid = token >= 0 && request >= 0 && request < d.geometry[7] && col < d.geometry[8];
            if (valid) {
                int32_t page;
                if (col == reqCol) {
                    page = reqPage;
                } else {
                    page = Read<int32_t>(reqTable, int64_t(request) * reqStride + col);
                    reqCol = col;
                    reqPage = page;
                }
                host = page > 0 ? page * tokenSpan + token % tokenSpan : -1;
            } else {
                host = -1;
            }
            if (stateTable) {
                col = token >= 0 ? token / residentSpan : -1;
                valid = token >= 0 && state >= 0 && state < d.geometry[11] && col < d.geometry[12];
                if (valid) {
                    int32_t resident;
                    if (col == stCol) {
                        resident = stPage;
                    } else {
                        resident = Read<int32_t>(stateTable, int64_t(state) * stateStride + col);
                        stCol = col;
                        stPage = resident;
                    }
                    device = resident >= 0 && resident != d.geometry[15]
                        ? resident * residentSpan + token % residentSpan : -1;
                }
            }
        }
        if (host < 0 || host >= d.geometry[3]) host = -1;
    }

    __aicore__ inline int32_t LookupInsert(int32_t host, __ubuf__ int32_t * __restrict__ keysPtr,
                                           __ubuf__ int16_t * __restrict__ valuesPtr, int32_t size)
    {
        const uint32_t mixed = uint32_t(host) * 2654435761U;
        int32_t h = int32_t((uint64_t(mixed) * uint32_t(size)) >> 32);
        for (int32_t probe = 0; probe < size; ++probe) {
            const int32_t key = keysPtr[h];
            if (key == host) return h;
            if (key == -1) {
                keysPtr[h] = host;
                valuesPtr[h] = int16_t(-1);
                ++uniqueCold;
                return h;
            }
            if (++h == size) h = 0;
        }
        return -1;
    }

    __aicore__ inline int32_t LookupFind(int32_t host, const __ubuf__ int32_t * __restrict__ keysPtr,
                                         int32_t size) const
    {
        const uint32_t mixed = uint32_t(host) * 2654435761U;
        int32_t h = int32_t((uint64_t(mixed) * uint32_t(size)) >> 32);
        for (int32_t probe = 0; probe < size; ++probe) {
            const int32_t key = keysPtr[h];
            if (key == -1) return -1;
            if (key == host) return h;
            if (++h == size) h = 0;
        }
        return -1;
    }

    __aicore__ inline int32_t Lookup(int32_t host, bool insert = false)
    {
        const int32_t size = hashSize;
        auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
        auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
        uint32_t mixed = uint32_t(host) * 2654435761U;
        int32_t h = uint64_t(mixed) * uint32_t(size) >> 32;
        for (int32_t probe = 0; probe < size; ++probe) {
            int32_t key = keysPtr[h];
            if (key == -1) {
                if (!insert) return -1;
                keysPtr[h] = host;
                valuesPtr[h] = int16_t(-1);
                ++uniqueCold;
                return h;
            }
            if ((key & kHostMask) == host) return h;
            if (++h == size) h = 0;
        }
        return -1;
    }

    __aicore__ inline void PreloadHotBlocks(LocalTensor<int32_t> cache)
    {
        hotBlkCached = false;
        const int32_t blockSpan = d.geometry[16];
        if (!d.pointers[5] || request < 0 || blockSpan <= 0) return;
        const int32_t hotBlocks = (hot + blockSpan - 1) / blockSpan;
        if (hotBlocks <= 0 || hotBlocks > kTile || hotBlocks > d.geometry[17]) return;
        GlobalTensor<int32_t> blkG;
        blkG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[5]));
        Sync<HardEvent::S_MTE2>();
        DataCopyPad(cache, blkG[int64_t(request) * d.geometry[17]],
                    DataCopyExtParams{1, uint32_t(hotBlocks * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        hotBlkCache = cache;
        hotBlkCached = true;
    }

    __aicore__ inline int32_t Physical(int32_t slot)
    {
        const int32_t blockSpan = d.geometry[16];
        if (hotBlkCached) {
            if (blockSpan == 128) {
                return hotBlkCache.GetValue(slot >> 7) * 128 + (slot & 127);
            }
            return hotBlkCache.GetValue(slot / blockSpan) * blockSpan + (slot % blockSpan);
        }
        const int32_t col = slot / blockSpan;
        int32_t block;
        if (col == blkCol) {
            block = blkPage;
        } else {
            block = Read<int32_t>(d.pointers[5], int64_t(request) * d.geometry[17] + col);
            blkCol = col;
            blkPage = block;
        }
        return block * blockSpan + slot % blockSpan;
    }

    __aicore__ inline void Scalar(uint64_t address, int64_t index, int32_t value)
    {
        io.SetValue(0, value);
        Store(address, index, io, 1);
    }

    // Persist mutated hot tags directly via batched 4-byte MTE3 stores so the
    // full hot-tag row does not need to stay resident in UB.
    __aicore__ inline void FlushTags(GlobalTensor<int32_t> &globalTags, LocalTensor<int32_t> &tagStage,
                                     const int32_t *tagSlots, int32_t &tagCount)
    {
        if (!d.pointers[6] || !tagCount) {
            tagCount = 0;
            return;
        }
        const int64_t rowBase = int64_t(state) * hot;
        Sync<HardEvent::S_MTE3>();
        for (int32_t i = 0; i < tagCount; ++i) {
            DataCopyPad(globalTags[rowBase + tagSlots[i]], tagStage[i * 8],
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
        }
        Sync<HardEvent::MTE3_S>();
        tagCount = 0;
    }

    __aicore__ inline void FlushTagsAsync(GlobalTensor<int32_t> &globalTags, LocalTensor<int32_t> *tagStages,
                                          const int32_t *tagSlots, int32_t &tagCount,
                                          int32_t &tagBuf, bool *tagBusy)
    {
        if (!d.pointers[6] || !tagCount) {
            tagCount = 0;
            return;
        }
        static constexpr event_t kTagEv[2] = {EVENT_ID4, EVENT_ID5};
        const int64_t rowBase = int64_t(state) * hot;
        SetFlag<HardEvent::S_MTE3>(kTagEv[tagBuf]);
        WaitFlag<HardEvent::S_MTE3>(kTagEv[tagBuf]);
        for (int32_t i = 0; i < tagCount; ++i) {
            DataCopyPad(globalTags[rowBase + tagSlots[i]], tagStages[tagBuf][i * 8],
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_S>(kTagEv[tagBuf]);
        tagBusy[tagBuf] = true;
        tagCount = 0;
        tagBuf ^= 1;
        if (tagBusy[tagBuf]) {
            WaitFlag<HardEvent::MTE3_S>(kTagEv[tagBuf]);
            tagBusy[tagBuf] = false;
        }
    }

    __aicore__ inline bool PublishResident(bool allowMixed = false)
    {
        // Reuse the union scratch before constructing any hash/LRU state.
        // Restrict geometry so all vector integer/fp32 conversions are exact;
        // the general union path retains the full ABI outside this fast path.
        const int32_t cols = d.geometry[8];
        const int32_t mappedBase = 10 * kTile;
        const int32_t coldBase = mappedBase + (cols + 7) / 8 * 8;
        const int32_t neededOrderWords = allowMixed ? coldBase + cols : mappedBase + cols;
        if (!d.pointers[3] || !d.pointers[4] || request < 0 || request >= d.geometry[7] ||
            state >= d.geometry[11] || cols <= 0 || cols > kMaxResidentColumns || cols != d.geometry[12] ||
            cols > hashSize || cols * int32_t(sizeof(int32_t)) > valuesBytes ||
            neededOrderWords > orderWords || hot < int32_t(kResolverArch22MinResidentHot) ||
            topk < kTile || topk > 2048 || topk % kTile ||
            d.geometry[10] != 128 || d.geometry[14] != 128 || d.geometry[16] != 128) return false;
        auto residentValues = valuesBuffer.Get<int32_t>();
        auto mappedTable = order[mappedBase];
        auto coldPages = order[allowMixed ? coldBase : mappedBase].ReinterpretCast<float>();
        GlobalTensor<int32_t> source, resident, logical;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[3]));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
        DataCopyPad(keys, source[int64_t(request) * d.geometry[9]],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(residentValues, resident[int64_t(state) * d.geometry[13]],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        bool hasCold = false;
        for (int32_t col = 0; col < cols; ++col) {
            int32_t hostPage = keys.GetValue(col), devicePage = residentValues.GetValue(col);
            int64_t host = int64_t(hostPage) * 128;
            if (hostPage <= 0 || host >= int64_t(d.geometry[3])) host = -128;
            else if (host + 127 >= int64_t(d.geometry[3])) return false;
            int64_t device = devicePage >= 0 && devicePage != int64_t(d.geometry[15])
                ? int64_t(devicePage) * 128 : -128;
            const bool cold = host >= 0 && device < 0;
            if (cold && !allowMixed) return false;
            hasCold |= cold;
            if (allowMixed) coldPages.SetValue(col, cold ? 1.0f : 0.0f);
            int64_t mapped = device < 0 ? -128 : int64_t(devicePage) * d.geometry[19];
            if (device > INT32_MAX - 127 || mapped > INT32_MAX - 127) return false;
            if (d.geometry[23] && mapped >= 0) {
                if (mapped >= int64_t(d.geometry[23])) mapped = -128;
                else if (mapped + 127 >= int64_t(d.geometry[23])) return false;
            }
            keys.SetValue(col, int32_t(host));
            residentValues.SetValue(col, int32_t(device));
            mappedTable.SetValue(col, int32_t(mapped));
        }
        auto token = order;
        auto safe = order[kTile];
        auto column = order[2 * kTile];
        auto offset = order[3 * kTile];
        auto result = order[4 * kTile];
        auto floats = order[5 * kTile].ReinterpretCast<float>();
        auto lower = order[6 * kTile];
        auto upper = order[7 * kTile];
        auto zeros = order[8 * kTile];
        auto mask = order[9 * kTile].ReinterpretCast<uint8_t>();
        auto tokenMask = order[9 * kTile + kTile / 4].ReinterpretCast<uint8_t>();
        Sync<HardEvent::S_V>();
        Duplicate(lower, int32_t(-1), kTile);
        Duplicate(upper, cols * 128 - 1, kTile);
        Duplicate(zeros, int32_t(0), kTile);
        PipeBarrier<PIPE_V>();
        const bool compact = d.geometry[23] != 0;
        if (hasCold) {
            // Only the request leader enters this path. Prove every live row
            // before publishing anything: a later row may require Hot/LRU
            // mutation and the fallback then owns the entire request output.
            for (int32_t row = first; row < end; ++row) {
                for (int32_t base = 0; base < topk; base += kTile) {
                    DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                                DataCopyExtParams{1, uint32_t(kTile * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_V>();
                    Max(safe, token, zeros, kTile);
                    PipeBarrier<PIPE_V>();
                    Min(safe, safe, upper, kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), kTile);
                    PipeBarrier<PIPE_V>();
                    Cast(floats, token, RoundMode::CAST_NONE, kTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask, floats, 0.0f, CMPMODE::GE, kTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, kTile);
                    PipeBarrier<PIPE_V>();
                    And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
                        mask.ReinterpretCast<uint16_t>(), kTile / 16);
                    PipeBarrier<PIPE_V>();
                    Gather(floats, coldPages, column.ReinterpretCast<uint32_t>(), 0, uint32_t(kTile));
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask, floats, 0.0f, CMPMODE::GT, kTile);
                    PipeBarrier<PIPE_V>();
                    And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                        tokenMask.ReinterpretCast<uint16_t>(), kTile / 16);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto words = mask.ReinterpretCast<uint32_t>();
                    for (int32_t word = 0; word < kTile / 32; ++word) {
                        if (words.GetValue(word)) return false;
                    }
                    Sync<HardEvent::V_MTE2>();
                }
            }
        }
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t n = topk - base < kTile ? topk - base : kTile;
                DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                            DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                // Clamp the Gather address before accessing UB. Original
                // int32 tokens are used only for validity, never as offsets.
                Max(safe, token, zeros, n);
                PipeBarrier<PIPE_V>();
                Min(safe, safe, upper, n);
                PipeBarrier<PIPE_V>();
                ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(offset.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                Sub(offset, safe, offset, n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), n);
                PipeBarrier<PIPE_V>();
                // Casting the original token can round large int32 values, but
                // cols is capped at kMaxResidentColumns in this fast path, so
                // both comparisons against [0, cols * 128) stay exact.
                Cast(floats, token, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, n);
                PipeBarrier<PIPE_V>();
                And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
                    mask.ReinterpretCast<uint16_t>(), n / 16);
                PipeBarrier<PIPE_V>();
                for (int32_t kind = 0; kind < 3; ++kind) {
                    if (kind == 2 && !d.pointers[9]) continue;
                    auto table = kind == 0 ? keys : (kind == 1 ? residentValues : mappedTable);
                    Gather(result, table, column.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
                    PipeBarrier<PIPE_V>();
                    Add(result, result, offset, n);
                    PipeBarrier<PIPE_V>();
                    Max(result, result, lower, n);
                    PipeBarrier<PIPE_V>();
                    Select(result.ReinterpretCast<float>(), tokenMask, result.ReinterpretCast<float>(),
                           lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                    PipeBarrier<PIPE_V>();
                    int32_t kept = n;
                    bool packed = false;
                    if ((kind == 1 && !compact) || (kind == 2 && compact)) {
                        // Only the sign is tested in fp32. GatherMask copies
                        // the original integer payload without rounding IDs.
                        Cast(floats, result, RoundMode::CAST_NONE, n);
                        PipeBarrier<PIPE_V>();
                        CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_S>();
                        auto words = mask.ReinterpretCast<uint32_t>();
                        for (int32_t word = 0; word < n / 32; ++word) {
                            packed |= words.GetValue(word) != UINT32_MAX;
                        }
                        if (packed) {
                            GatherMaskParams params;
                            params.repeatTimes = 1;
                            params.src0BlockStride = 1;
                            params.src0RepeatStride = 8;
                            params.src1RepeatStride = 8;
                            uint64_t reserved = 0;
                            Sync<HardEvent::S_V>();
                            GatherMask(io.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(),
                                       words, true, uint32_t(n), params, reserved);
                            PipeBarrier<PIPE_V>();
                            Sync<HardEvent::V_S>();
                            kept = int32_t(reserved);
                        }
                    }
                    Sync<HardEvent::V_S>();
                    if (kind == 0) {
                        Store(d.pointers[10], int64_t(row) * topk + base, result, n);
                    } else if (kind == 1) {
                        if (!compact) count += kept;
                        Store(d.pointers[8], int64_t(row) * topk + base, result, n);
                    } else if (compact) {
                        Store(d.pointers[9], int64_t(row) * d.geometry[18] + compactCount,
                              packed ? io : result, kept);
                        compactCount += kept;
                    } else {
                        Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, result, n);
                    }
                    Sync<HardEvent::S_V>();
                }
                if (d.pointers[15]) {
                    Sync<HardEvent::V_S>();
                    Store(d.pointers[15], (int64_t(row) * topk + base) * (d.geometry[24] ? 1 : 4),
                          zeros.ReinterpretCast<uint8_t>(), n * (d.geometry[24] ? 1 : 4));
                }
                Sync<HardEvent::V_MTE2>();
            }
            Sync<HardEvent::V_S>();
            if (compact) {
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, lower,
                          topk - base < kTile ? topk - base : kTile);
                }
                count = compactCount;
            }
            Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
            Scalar(d.pointers[14], row, 0);
            Store(d.pointers[17], int64_t(row) * 8, zeros, 8);
        }
        return true;
    }

    // order[] (capacity orderWords = permWords + 10 * kTile) is shared across
    // passes without clobbering live state:
    //  0. PublishResident [0, 10 * kTile) + mapped/cold tables above it
    //  1. union scratch   [0, kPageBase + 2 * windowColumns)  <= orderWords
    //  2. int16 perm      [0, permWords) + hitBitmap [permWords, permWords + hitBitmapWords)
    //  3. miss-scan tiles [permWords, permWords + 3 * kTile)  (vecScan)
    //  4. emit + tagStage [permWords, permWords + 10 * kTile) (EmitHandoff / inline emit)
    // Every guard sizes its region against orderWords, not hot.
    static constexpr int32_t kVecBase = 0;                       // 14 tiles
    static constexpr int32_t kMaskBase = 14 * kTile;             // 4 bit masks
    static constexpr int32_t kPageBase = 16 * kTile;             // two page rows

    // windowColumns is the UB pitch: the second page row starts after a whole
    // aligned window so both rows keep the 32-byte alignment DataCopyPad wants.
    // validColumns is the number of entries available in each GM row.
    __aicore__ inline void LoadUnionPages(int32_t windowOffset, int32_t windowColumns, int32_t validColumns)
    {
        GlobalTensor<int32_t> source, resident;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[3]));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
        auto srcPages = order[kPageBase];
        auto resPages = order[kPageBase + windowColumns];
        DataCopyPad(srcPages, source[int64_t(request) * d.geometry[9] + windowOffset],
                    DataCopyExtParams{1, uint32_t(validColumns * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(resPages, resident[int64_t(state) * d.geometry[13] + windowOffset],
                    DataCopyExtParams{1, uint32_t(validColumns * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
    }

    // Everything about a token tile that does not depend on the page window: the
    // clamped token, its page column and offset, and the token-range mask. The
    // window loop reuses all of it, so a wide table only repeats the gathers.
    __aicore__ inline void LoadTile(int32_t row, int32_t base, int32_t n)
    {
        const int32_t cols = d.geometry[8];
        auto token = order[kVecBase + 0 * kTile];
        auto safe = order[kVecBase + 1 * kTile];
        auto column = order[kVecBase + 2 * kTile];
        auto offset = order[kVecBase + 3 * kTile];
        auto floats = order[kVecBase + 6 * kTile].ReinterpretCast<float>();
        auto lower = order[kVecBase + 7 * kTile];
        auto upper = order[kVecBase + 8 * kTile];
        auto zeros = order[kVecBase + 9 * kTile];
        auto vMask = order[kMaskBase].ReinterpretCast<uint8_t>();
        auto vHostMask = order[kMaskBase + 3 * kTile / 4].ReinterpretCast<uint8_t>();
        GlobalTensor<int32_t> logical;
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
        DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                    DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
        Duplicate(lower, int32_t(-1), n);
        Duplicate(upper, cols * 128 - 1, n);
        Duplicate(zeros, int32_t(0), n);
        PipeBarrier<PIPE_V>();
        // Clamp, then derive column/offset with shifts only: no division.
        Max(safe, token, zeros, n);
        PipeBarrier<PIPE_V>();
        Min(safe, safe, upper, n);
        PipeBarrier<PIPE_V>();
        ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offset.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Sub(offset, safe, offset, n);
        PipeBarrier<PIPE_V>();
        // token validity: 0 <= token < cols * 128. The exclusive bound is tested
        // on the int32 difference and only its sign reaches fp32: casting the
        // token itself rounds values above 2^24 onto the bound, so the last valid
        // token of a wide table would be dropped.
        Cast(floats, token, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        Adds(safe, token, -(cols * 128), n);
        PipeBarrier<PIPE_V>();
        Cast(floats, safe, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vHostMask, floats, 0.0f, CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        And(vHostMask.ReinterpretCast<uint16_t>(), vHostMask.ReinterpretCast<uint16_t>(),
            vMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
    }

    // Vectorized page translation of one tile inside one page window: token ->
    // host/device. The window owns the columns [windowOffset, windowOffset + validColumns), so
    // a table wider than the scratch above the union tiles just takes another
    // pass with the same tiles. With `accumulate` the result is merged into
    // hostV/devV, which the caller initialised to -1; without it, it is the
    // whole answer and the tiles are handed back directly.
    __aicore__ inline void TranslateTileWindow(int32_t n, int32_t windowOffset, int32_t validColumns,
                                               bool accumulate, LocalTensor<int32_t> srcPages,
                                               LocalTensor<int32_t> resPages,
                                               LocalTensor<int32_t> &hostV, LocalTensor<int32_t> &devV)
    {
        auto column = order[kVecBase + 2 * kTile];
        auto offset = order[kVecBase + 3 * kTile];
        auto colByte = order[kVecBase + 12 * kTile];
        // safe is dead after LoadTile derived column/offset, so the window pass
        // reuses it as the window offset tile.
        auto safe = order[kVecBase + 1 * kTile];
        // A single window writes straight into the caller's tiles, so the only
        // thing a window pass needs is a place to stage its own gather.
        LocalTensor<int32_t> hostW = accumulate ? order[kVecBase + 10 * kTile] : hostV;
        LocalTensor<int32_t> devW = accumulate ? order[kVecBase + 11 * kTile] : devV;
        auto floats = order[kVecBase + 6 * kTile].ReinterpretCast<float>();
        auto lower = order[kVecBase + 7 * kTile];
        auto upper = order[kVecBase + 8 * kTile];
        auto zeros = order[kVecBase + 9 * kTile];
        auto vMask = order[kMaskBase].ReinterpretCast<uint8_t>();
        auto vWin = order[kMaskBase + kTile / 4].ReinterpretCast<uint8_t>();
        auto vPageMask = order[kMaskBase + 2 * kTile / 4].ReinterpretCast<uint8_t>();
        auto vHostMask = order[kMaskBase + 3 * kTile / 4].ReinterpretCast<uint8_t>();
        if (accumulate) {
            // Window membership is decided against the absolute page index, so
            // every comparison is against a non-negative bound.
            Cast(floats, column, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(vWin, floats, float(windowOffset), CMPMODE::GE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(vMask, floats, float(windowOffset + validColumns), CMPMODE::LT, n);
            PipeBarrier<PIPE_V>();
            And(vWin.ReinterpretCast<uint16_t>(), vWin.ReinterpretCast<uint16_t>(),
                vMask.ReinterpretCast<uint16_t>(), n / 16);
            PipeBarrier<PIPE_V>();
            // The gather index is relative to the window; clamp it so the
            // references of another window read a legal slot. The mask above
            // already rejected them, and column stays absolute for the next pass.
            Duplicate(safe, windowOffset, n);
            PipeBarrier<PIPE_V>();
            Duplicate(upper, validColumns - 1, n);
            PipeBarrier<PIPE_V>();
            Sub(colByte, column, safe, n);
            PipeBarrier<PIPE_V>();
            Max(colByte, colByte, zeros, n);
            PipeBarrier<PIPE_V>();
            Min(colByte, colByte, upper, n);
            PipeBarrier<PIPE_V>();
            ShiftLeft(colByte.ReinterpretCast<uint32_t>(), colByte.ReinterpretCast<uint32_t>(),
                      uint32_t(2), n);
        } else {
            ShiftLeft(colByte.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(),
                      uint32_t(2), n);
        }
        PipeBarrier<PIPE_V>();
        // host = page * 128 + offset, gated by page > 0, token range and hostRows.
        Gather(hostW, srcPages, colByte.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();
        Cast(floats, hostW, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GT, n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(hostW.ReinterpretCast<uint32_t>(), hostW.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Add(hostW, hostW, offset, n);
        PipeBarrier<PIPE_V>();
        Select(hostW.ReinterpretCast<float>(), vMask, hostW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Select(hostW.ReinterpretCast<float>(), vHostMask, hostW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Cast(floats, hostW, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, float(int32_t(d.geometry[3])), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        Select(hostW.ReinterpretCast<float>(), vPageMask, hostW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        // device = resident * 128 + offset, gated by resident >= 0, non-null
        // block and the same token range.
        Gather(devW, resPages, colByte.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();
        Cast(floats, devW, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, float(int32_t(d.geometry[15])), CMPMODE::NE, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vPageMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        ShiftLeft(devW.ReinterpretCast<uint32_t>(), devW.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Add(devW, devW, offset, n);
        PipeBarrier<PIPE_V>();
        Select(devW.ReinterpretCast<float>(), vMask, devW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Select(devW.ReinterpretCast<float>(), vHostMask, devW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        if (accumulate) {
            Select(hostV.ReinterpretCast<float>(), vWin, hostW.ReinterpretCast<float>(),
                   hostV.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Select(devV.ReinterpretCast<float>(), vWin, devW.ReinterpretCast<float>(),
                   devV.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void UnionTile(int32_t row, int32_t base, int32_t n, bool handoff, bool stageHash,
                                     int32_t windowColumns, int32_t windows, bool pagesLoaded)
    {
        auto host = order[kVecBase + 4 * kTile];
        auto device = order[kVecBase + 5 * kTile];
        auto floats = order[kVecBase + 6 * kTile].ReinterpretCast<float>();
        auto lower = order[kVecBase + 7 * kTile];
        // The compaction below runs after the window loop, so it reuses the
        // window tile (11) and the spare tile (13).
        auto stage = order[kVecBase + 11 * kTile];
        auto keptHost = order[kVecBase + 13 * kTile];
        auto vMask = order[kMaskBase].ReinterpretCast<uint8_t>();
        auto vPageMask = order[kMaskBase + 2 * kTile / 4].ReinterpretCast<uint8_t>();
        LoadTile(row, base, n);
        if (windows > 1) {
            Duplicate(host, int32_t(-1), n);
            Duplicate(device, int32_t(-1), n);
            PipeBarrier<PIPE_V>();
        }
        for (int32_t window = 0; window < windows; ++window) {
            const int32_t windowOffset = window * windowColumns;
            const int32_t remaining = int32_t(d.geometry[8]) - windowOffset;
            const int32_t validColumns = remaining < windowColumns ? remaining : windowColumns;
            if (!pagesLoaded) {
                // The previous window's gathers read these rows, so the reload
                // has to wait for the vector pipe.
                Sync<HardEvent::V_MTE2>();
                LoadUnionPages(windowOffset, windowColumns, validColumns);
            }
            TranslateTileWindow(n, windowOffset, validColumns, windows > 1,
                                order[kPageBase], order[kPageBase + windowColumns], host, device);
        }
        if (handoff) {
            // host/device come from the vector pipe, so order them before MTE3.
            Sync<HardEvent::V_S>();
            // resolved is dense, but Attention keeps its own row pitch, so the
            // device staging uses the stride the emit stores with.
            Store(d.pointers[10], int64_t(row) * topk + base, host, n);
            Store(d.pointers[9], int64_t(row) * int64_t(d.geometry[18]) + base, device, n);
        }
        // cold = device < 0 && host >= 0.
        Cast(floats, device, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        Cast(floats, host, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vPageMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        uint64_t hostCount = 0;
        auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
        auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
        const int32_t hSize = hashSize;
        if (stageHash) {
            // Stage hash slot index h (>= 0) directly into pointers[8] so
            // EmitHandoff indexes keys[h]/values[h] in O(1) without re-hashing.
            auto keptPos = order[kVecBase + 12 * kTile];
            GatherMask(keptHost.ReinterpretCast<uint32_t>(), host.ReinterpretCast<uint32_t>(),
                       vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, hostCount);
            PipeBarrier<PIPE_V>();
            if (int32_t(hostCount) == n) {
                Sync<HardEvent::V_S>();
                auto *khPtr = reinterpret_cast<__ubuf__ int32_t *>(keptHost.GetPhyAddr());
                auto *stPtr = reinterpret_cast<__ubuf__ int32_t *>(stage.GetPhyAddr());
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t h = LookupInsert(khPtr[i], keysPtr, valuesPtr, hSize);
                    if (h < 0) error = -1;
                    stPtr[i] = h;
                }
                references += n;
            } else {
                Duplicate(stage, int32_t(-1), n);
                PipeBarrier<PIPE_V>();
                if (hostCount > 0) {
                    auto idxTmp = order[kVecBase + 6 * kTile];
                    CreateVecIndex(idxTmp, int32_t(0), uint32_t(n));
                    PipeBarrier<PIPE_V>();
                    uint64_t posCount = 0;
                    GatherMask(keptPos.ReinterpretCast<uint32_t>(), idxTmp.ReinterpretCast<uint32_t>(),
                               vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, posCount);
                    PipeBarrier<PIPE_V>();
                }
                Sync<HardEvent::V_S>();
                auto *khPtr = reinterpret_cast<__ubuf__ int32_t *>(keptHost.GetPhyAddr());
                auto *kpPtr = reinterpret_cast<__ubuf__ int32_t *>(keptPos.GetPhyAddr());
                auto *stPtr = reinterpret_cast<__ubuf__ int32_t *>(stage.GetPhyAddr());
                const int32_t cnt = int32_t(hostCount);
                for (int32_t i = 0; i < cnt; ++i) {
                    const int32_t h = LookupInsert(khPtr[i], keysPtr, valuesPtr, hSize);
                    if (h < 0) error = -1;
                    stPtr[kpPtr[i]] = h;
                }
                references += cnt;
            }
            Store(d.pointers[8], int64_t(row) * topk + base, stage, n);
        } else {
            // Staging reuses the device output buffer: cold host or -1.
            Select(stage.ReinterpretCast<float>(), vMask, host.ReinterpretCast<float>(),
                   lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_S>();
            Store(d.pointers[8], int64_t(row) * topk + base, stage, n);
            // Compact the cold hosts and insert each distinct host into the union.
            Sync<HardEvent::S_V>();
            GatherMask(keptHost.ReinterpretCast<uint32_t>(), host.ReinterpretCast<uint32_t>(),
                       vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, hostCount);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_S>();
            auto *khPtr = reinterpret_cast<__ubuf__ int32_t *>(keptHost.GetPhyAddr());
            const int32_t cnt = int32_t(hostCount);
            for (int32_t i = 0; i < cnt; ++i) {
                if (LookupInsert(khPtr[i], keysPtr, valuesPtr, hSize) < 0) error = -1;
            }
            references += cnt;
        }
    }

    // One program owns one request group. Block b resolves the b-th distinct
    // request: the rows of a request are contiguous in the request table, so
    // the owner is found by scanning that table rather than by taking the
    // block index as the row. Programs past the last group either publish a
    // padded row (valid_rows < rows) or exit, which keeps every owner inside
    // the first wave even when rows exceeds the vector core count.
    __aicore__ inline bool SelectGroup(int32_t validRows, int32_t block)
    {
        if (block >= validRows) {
            first = block;
            end = block + 1;
            return block < rows;
        }
        GlobalTensor<int32_t> table;
        table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[1]));
        DataCopyPad(io, table[0], DataCopyExtParams{1, uint32_t(validRows * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        int32_t groups = 0, start = -1, stop = validRows, previous = -1;
        for (int32_t row = 0; row < validRows; ++row) {
            const int32_t req = io.GetValue(row);
            if (row == 0 || req != previous) {
                if (++groups == block + 1) start = row;
                else if (groups == block + 2) {
                    stop = row;
                    break;
                }
            }
            previous = req;
        }
        if (start < 0) return false;
        first = start;
        end = stop;
        return true;
    }

    __aicore__ inline bool BindRow(int32_t row, int32_t validRows)
    {
        request = row < validRows ? Request(row) : -1;
        state = request;
        if (d.pointers[2]) {
            state = request >= 0 && request < d.geometry[5] ? Read<int32_t>(d.pointers[2], request) : -1;
        }
        return state >= 0 && state < d.geometry[6] && row < validRows;
    }

    // Vectorized emit fed by the union pass' GM handoff. It reads the staging
    // row (cold host or -1) and the device row, patches the cold references with
    // their assigned slot, maps Attention and writes both back. No page table is
    // needed here, so this works for any table width.
    __aicore__ inline void EmitHandoff(int32_t emitBase, int32_t maskBase, int32_t tagStageBase, bool deferTags)
    {
        const bool compact = d.geometry[23] != 0;
        const int64_t attentionCapacity = d.geometry[23];
        const int32_t gap = int32_t(d.geometry[19]);
        const int64_t attentionStride = d.geometry[18];
        const uint64_t deviceOut = d.pointers[8];
        const uint64_t stagingBase = d.pointers[8];
        const uint64_t deviceIn = d.pointers[9];
        const uint64_t attentionOut = d.pointers[9];
        auto devV = order[emitBase + 0 * kTile];
        auto stageV = order[emitBase + 1 * kTile];
        auto blkTile = order[emitBase + 2 * kTile];
        auto minusOne = order[emitBase + 3 * kTile];
        auto tagStageB = order[emitBase + 4 * kTile];
        auto scratch = order[emitBase + 5 * kTile];
        // coldPos/coldHost are consumed before high/result are written, so
        // Tiles 6 and 7 are reused, freeing Tile 2 (hotBlkCache) and Tile 4 (Ping-Pong tagStageB).
        auto coldPos = order[emitBase + 6 * kTile];
        auto coldHost = order[emitBase + 7 * kTile];
        auto high = order[emitBase + 6 * kTile];
        auto result = order[emitBase + 7 * kTile];
        auto rowOut = order[emitBase + 8 * kTile];
        auto vMask = order[maskBase].ReinterpretCast<uint8_t>();
        auto tagStageA = order[tagStageBase];
        LocalTensor<int32_t> tagStages[2] = {tagStageA, tagStageB};
        auto perm = order.ReinterpretCast<int16_t>();
        GlobalTensor<int32_t> stageG, devG, globalTags;
        stageG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(stagingBase));
        devG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(deviceIn));
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[6]));
        int32_t tagSlots[kTagBatch];
        int32_t rank = 0, buffered = 0, tagCount = 0;
        int32_t tagBuf = 0;
        bool tagBusy[2] = {false, false};
        static constexpr event_t kTagEv[2] = {EVENT_ID4, EVENT_ID5};
        const int64_t swapBase = int64_t(first) * topk;
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        PreloadHotBlocks(blkTile);
        Duplicate(minusOne, int32_t(-1), kTile);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t extent = topk - base < kTile ? topk - base : kTile;
                // staging (physical) is dense; the staged device ids live in the
                // Attention row itself, so they follow its padded pitch.
                const int64_t stageAt = int64_t(row) * topk + base;
                const int64_t deviceAt = int64_t(row) * attentionStride + base;
                DataCopyPad(stageV, stageG[stageAt],
                            DataCopyExtParams{1, uint32_t(extent * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                DataCopyPad(devV, devG[deviceAt],
                            DataCopyExtParams{1, uint32_t(extent * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                // Both tiles are read by vector ops next, so this must be MTE2_V.
                Sync<HardEvent::MTE2_V>();
                // A cold reference is one the union staged a host for.
                Cast(scratch.ReinterpretCast<float>(), stageV, RoundMode::CAST_NONE, extent);
                PipeBarrier<PIPE_V>();
                CompareScalar(vMask, scratch.ReinterpretCast<float>(), 0.0f, CMPMODE::GE, extent);
                PipeBarrier<PIPE_V>();
                // CreateVecIndex seeds its first block with scalar stores and
                // derives the rest from them, so the vector writes above have to
                // reach UB before the tile is reused as the index source.
                Sync<HardEvent::V_S>();
                CreateVecIndex(scratch, int32_t(0), uint32_t(extent));
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_S>();
                uint64_t coldCount = 0, coldHosts = 0;
                GatherMask(coldPos, scratch, vMask.ReinterpretCast<uint32_t>(), true, uint32_t(extent), params,
                           coldCount);
                PipeBarrier<PIPE_V>();
                GatherMask(coldHost, stageV, vMask.ReinterpretCast<uint32_t>(), true, uint32_t(extent), params,
                           coldHosts);
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_S>();
                if (coldCount != coldHosts) {
                    error = -1;
                    return;
                }
                auto *cpPtr = reinterpret_cast<__ubuf__ int32_t *>(coldPos.GetPhyAddr());
                auto *chPtr = reinterpret_cast<__ubuf__ int32_t *>(coldHost.GetPhyAddr());
                auto *devPtr = reinterpret_cast<__ubuf__ int32_t *>(devV.GetPhyAddr());
                auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
                auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
                auto *permPtr = reinterpret_cast<__ubuf__ int16_t *>(perm.GetPhyAddr());
                auto *ioPtr = reinterpret_cast<__ubuf__ int32_t *>(io.GetPhyAddr());
                const bool fastBlk128 = hotBlkCached && d.geometry[16] == 128;
                auto *blkPtr = reinterpret_cast<__ubuf__ int32_t *>(hotBlkCache.GetPhyAddr());
                const int32_t cCnt = int32_t(coldCount);
                for (int32_t i = 0; i < cCnt; ++i) {
                    const int32_t local = cpPtr[i];
                    // stageV carries the hash slot index h directly from Phase 1.
                    const int32_t h = chPtr[i];
                    const int32_t assigned = int32_t(valuesPtr[h]);
                    if (assigned >= 0) {
                        devPtr[local] = fastBlk128
                            ? (blkPtr[assigned >> 7] * 128 + (assigned & 127))
                            : Physical(assigned);
                        continue;
                    }
                    const int32_t host = keysPtr[h] & kHostMask;
                    const int32_t slot = int32_t(permPtr[hot - 1 - rank]);
                    const int32_t physical = fastBlk128
                        ? (blkPtr[slot >> 7] * 128 + (slot & 127))
                        : Physical(slot);
                    valuesPtr[h] = int16_t(slot);
                    keysPtr[h] = kMissKey | host;
                    if (!deferTags) {
                        tagStages[tagBuf].SetValue(tagCount * 8, host);
                        tagSlots[tagCount++] = slot;
                        if (tagCount == kTagBatch) FlushTagsAsync(globalTags, tagStages, tagSlots, tagCount, tagBuf, tagBusy);
                    }
                    ioPtr[buffered] = host;
                    ioPtr[kTile + buffered] = physical;
                    ++rank;
                    if (++buffered == kTile || rank == misses) {
                        Store(d.pointers[12], swapBase + rank - buffered, io, buffered);
                        Store(d.pointers[13], swapBase + rank - buffered, io[kTile], buffered);
                        buffered = 0;
                    }
                    devPtr[local] = physical;
                }
                if (compact) {
                    // C8 consumes a stable compaction of in-capacity mapped IDs.
                    // Reuse the union's resolved device IDs instead of translating
                    // resident references through both page tables again. Keep
                    // the mapping in int64, matching the scalar fallback even
                    // for out-of-range device IDs and large attention strides.
                    auto *resPtr = reinterpret_cast<__ubuf__ int32_t *>(result.GetPhyAddr());
                    int32_t kept = 0;
                    if (gap == 128) {
                        for (int32_t i = 0; i < extent; ++i) {
                            const int32_t device = devPtr[i];
                            if (device >= 0 && int64_t(device) < attentionCapacity) {
                                resPtr[kept++] = device;
                            }
                        }
                    } else {
                        const int64_t gap64 = int64_t(gap);
                        for (int32_t i = 0; i < extent; ++i) {
                            const int32_t device = devPtr[i];
                            if (device < 0) continue;
                            const int64_t mapped = int64_t(device >> 7) * gap64 + (device & 127);
                            if (mapped >= 0 && mapped < attentionCapacity) {
                                resPtr[kept++] = int32_t(mapped);
                            }
                        }
                    }
                    Store(deviceOut, stageAt, devV, extent);
                    Store(attentionOut, int64_t(row) * attentionStride + compactCount, result, kept);
                    compactCount += kept;
                    Sync<HardEvent::S_MTE2>();
                    continue;
                }
                Sync<HardEvent::S_V>();
                Cast(scratch.ReinterpretCast<float>(), devV, RoundMode::CAST_NONE, extent);
                PipeBarrier<PIPE_V>();
                CompareScalar(vMask, scratch.ReinterpretCast<float>(), 0.0f, CMPMODE::GE, extent);
                PipeBarrier<PIPE_V>();
                ShiftRight(high.ReinterpretCast<uint32_t>(), devV.ReinterpretCast<uint32_t>(), uint32_t(7), extent);
                PipeBarrier<PIPE_V>();
                Muls(high, high, gap - 128, extent);
                PipeBarrier<PIPE_V>();
                Add(result, devV, high, extent);
                PipeBarrier<PIPE_V>();
                Select(result.ReinterpretCast<float>(), vMask, result.ReinterpretCast<float>(),
                       minusOne.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, extent);
                PipeBarrier<PIPE_V>();
                uint64_t validCount = 0;
                GatherMask(scratch, devV, vMask.ReinterpretCast<uint32_t>(), true, uint32_t(extent), params,
                           validCount);
                PipeBarrier<PIPE_V>();
                count += int32_t(validCount);
                Sync<HardEvent::V_S>();
                Store(deviceOut, stageAt, devV, extent);
                Store(attentionOut, int64_t(row) * attentionStride + base, result, extent);
                Sync<HardEvent::S_MTE2>();
            }
            if (compact) {
                // Fill only after every staged device tile in this row was read.
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    const int32_t extent = topk - base < kTile ? topk - base : kTile;
                    Store(attentionOut, int64_t(row) * attentionStride + base, minusOne, extent);
                }
                count = compactCount;
            }
            rowOut.SetValue(0, count);
            Store(d.pointers[11], int64_t(row) * d.geometry[20], rowOut, 1);
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            rowOut.SetValue(0, swaps);
            Store(d.pointers[14], row, rowOut, 1);
            for (int32_t i = 0; i < 8; ++i) rowOut.SetValue(i, 0);
            if (row == first) {
                rowOut.SetValue(0, error);
                rowOut.SetValue(1, error ? 0 : references - misses);
                rowOut.SetValue(2, error ? 0 : misses);
            }
            Store(d.pointers[17], int64_t(row) * 8, rowOut, 8);
        }
        if (!deferTags) {
            FlushTagsAsync(globalTags, tagStages, tagSlots, tagCount, tagBuf, tagBusy);
            for (int32_t b = 0; b < 2; ++b) {
                if (tagBusy[b]) {
                    WaitFlag<HardEvent::MTE3_S>(kTagEv[b]);
                    tagBusy[b] = false;
                }
            }
        }
        hotBlkCached = false;
    }

    __aicore__ inline void AccumulateStats()
    {
        if (!d.pointers[16]) return;
        // A3 DMA atomics cannot carry across the two words of an INT64 counter.
        // All blocks (including padding) finish publishing rows before block 0 reads them.
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
        if (GetBlockIdx() != 0) return;

        GlobalTensor<int32_t> errors;
        errors.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[17]));
        int64_t hits = 0, cold = 0;
        constexpr int32_t batch = 2 * kTile / 8;
        for (int32_t base = 0; base < rows; base += batch) {
            const int32_t n = rows - base < batch ? rows - base : batch;
            DataCopy(io, errors[int64_t(base) * 8], n * 8);
            Sync<HardEvent::MTE2_S>();
            for (int32_t i = 0; i < n; ++i) {
                hits += io.GetValue(i * 8 + 1);
                cold += io.GetValue(i * 8 + 2);
            }
            Sync<HardEvent::S_MTE2>();
        }
        GlobalTensor<int64_t> stats;
        stats.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(d.pointers[16]));
        auto total = io.ReinterpretCast<int64_t>();
        DataCopyPad(total, stats, DataCopyExtParams{1, 16, 0, 0, 0}, DataCopyPadExtParams<int64_t>{});
        Sync<HardEvent::MTE2_S>();
        total.SetValue(0, total.GetValue(0) + hits);
        total.SetValue(1, total.GetValue(1) + cold);
        Store(d.pointers[16], 0, total, 2);
    }

    __aicore__ inline void ResetGroupState()
    {
        references = 0;
        uniqueCold = 0;
        misses = 0;
        error = 0;
        hotBlkCached = false;
        reqCol = -1;
        reqPage = 0;
        stCol = -1;
        stPage = 0;
        blkCol = -1;
        blkPage = 0;
    }

    __aicore__ inline void Process()
    {
        for (int32_t block = GetBlockIdx(); block < rows; block += GetBlockNum()) {
            ResetGroupState();
            ProcessBlock(block);
        }
        AccumulateStats();
    }

    __aicore__ inline void ProcessBlock(int32_t block)
    {
        int32_t validRows = rows;
        if (d.pointers[18]) {
            validRows = Read<int32_t>(d.pointers[18]);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        // The request table is small enough for one UB load in every decode
        // shape, so the slow path gives each program one request group; the
        // row-per-program mapping stays as the fallback for tables that do not
        // fit.
        const bool grouped = d.pointers[1] && rows <= 2 * kTile;
        first = block;
        end = first + 1;
        bool valid = BindRow(first, validRows);
        if (!grouped) {
            // The proof only reads the request tables, so every row of a
            // resident request publishes itself and the rows stay parallel.
            if (valid && PublishResident()) return;
            if (first < validRows && first && d.pointers[1] && Request(first - 1) == request) return;
            while (d.pointers[1] && end < validRows && Request(end) == request) ++end;
        } else {
            // Mixed requests retain a single writer for their union and all
            // rows, so a program owns the request group with its own index and
            // no follower programs exist. Ownership has to be settled before
            // the resident proof: a block whose own row belongs to an earlier
            // request would otherwise publish that row and return while the
            // group it owns still needs the swap-in path.
            if (!SelectGroup(validRows, block)) return;
            valid = BindRow(first, validRows);
            if (valid && PublishResident()) return;
        }
        if (!valid) {
            Publish(false);
            return;
        }
        if (PublishResident(true)) return;
        // One vector Duplicate replaces the scalar clear; the hash must be
        // ready before the first Lookup insert.
        Duplicate(keys, int32_t(-1), hashSize);
        Sync<HardEvent::V_S>();
        // Construct the entire cold union before inspecting or evicting Hot.
        // Descriptor fields are hoisted into locals: the compiler cannot
        // prove the opaque UB tensor ops do not alias the descriptor, so
        // every d.* access would otherwise re-load UB inside the hot loop.
        const uint64_t logicalBase = d.pointers[0];
        const int64_t logicalStride = d.geometry[4];
        // The output buffer is not written until Publish, so it carries the cold
        // host id for the later passes. A resident token stores -1 and never
        // enters the union.
        const uint64_t stagingBase = d.pointers[8];
        // The scratch (14 tiles, 3 masks, two page rows) is carved out of
        // order[], so a Hot row that cannot hold it keeps the scalar path instead
        // of writing past the buffer. The page rows sit above the tiles and that
        // free space decides the window width; both are copied with one
        // DataCopyPad each, so the second one has to start on a 32-byte boundary
        // and the width stays a multiple of eight words. A wider table is then
        // translated in several masked passes over the same tiles instead of
        // falling back to the scalar walk for the whole row.
        //
        // The vector path also needs whole 64-lane mask repeats: a partial tile
        // would keep mask bits from the previous CompareScalar. SFA top-k is a
        // multiple of 128, so requiring a multiple of 64 keeps every production
        // shape. It repeats the table bounds Translate() checks before reading
        // either row, and compares host ids in fp32, which cannot tell adjacent
        // ids apart once hostRows passes 2^24.
        const int32_t pageBudget = orderWords > kPageBase ? (orderWords - kPageBase) / 2 / 8 * 8 : 0;
        const int32_t wantedColumns = d.geometry[8] < pageBudget ? d.geometry[8] : pageBudget;
        const int32_t windowColumns = (wantedColumns + 7) / 8 * 8 > pageBudget
            ? pageBudget : (wantedColumns + 7) / 8 * 8;
        const int32_t windows = windowColumns > 0 ? (d.geometry[8] + windowColumns - 1) / windowColumns : 0;
        const bool vecUnion = d.pointers[3] && d.pointers[4] && d.geometry[8] > 0 &&
            d.geometry[8] == d.geometry[12] &&
            d.geometry[10] == 128 && d.geometry[14] == 128 &&
            windowColumns > 0 && orderWords >= kPageBase + 2 * windowColumns &&
            topk >= 64 && topk % 64 == 0 &&
            request >= 0 && request < d.geometry[7] &&
            state >= 0 && state < d.geometry[11] && d.geometry[3] <= (1 << 24) &&
            d.geometry[8] <= int64_t(INT32_MAX) / 128 &&
            // At 2^24 an adjacent int32 block ID can round to the sentinel.
            d.geometry[15] < kResidentNullBlockFp32Limit;
        // The union pass already computes host and device per reference, so it
        // hands them to GM: staging keeps its meaning in pointers[8], the device
        // id goes to pointers[9] (Attention, overwritten by the emit) and the
        // host id to pointers[10]. The emit pass then needs no page tables, which
        // is what lets it stay vectorized when the table is too wide for UB.
        // The device ids are staged at the Attention row pitch, so a padded row
        // keeps them inside its own row, while the host ids stay dense because
        // resolved is allocated rows x top-k.
        // The scalar union stages in order[0 .. kTile] and order[kTile .. 2 * kTile],
        // so handoff checks orderWords covers both tiles.
        const bool handoff = !d.pointers[15] && d.pointers[9] && d.pointers[10] &&
            d.geometry[16] == 128 &&
            d.geometry[18] >= topk && d.geometry[19] <= int64_t(INT32_MAX) &&
            orderWords >= 2 * kTile;
        const int32_t emitBase = permWords;
        const int32_t vecEmitMask = emitBase + 8 * kTile + 64;
        const int32_t vecEmitTagStage = emitBase + 9 * kTile;
        const bool vecEmitGM = handoff && topk >= 64 && topk % 64 == 0 &&
            emitBase + 10 * kTile <= orderWords;
        if (vecUnion && windows == 1) LoadUnionPages(0, windowColumns, int32_t(d.geometry[8]));
        for (int32_t row = first; row < end; ++row) {
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t n = topk - base < kTile ? topk - base : kTile;
                if (vecUnion) {
                    UnionTile(row, base, n, handoff, vecEmitGM, windowColumns, windows, windows == 1);
                    continue;
                }
                auto hostS = order[0];
                auto devS = order[kTile];
                auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
                auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
                auto *ioPtr = reinterpret_cast<__ubuf__ int32_t *>(io.GetPhyAddr());
                const int32_t hSize = hashSize;
                for (int32_t i = 0; i < n; ++i) {
                    int32_t host, device;
                    Translate(Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i), host, device);
                    const bool cold = device < 0 && host >= 0;
                    int32_t h = -1;
                    if (cold) {
                        ++references;
                        h = LookupInsert(host, keysPtr, valuesPtr, hSize);
                        if (h < 0) error = -1;
                    }
                    ioPtr[i] = cold ? (vecEmitGM ? h : host) : -1;
                    if (handoff) {
                        hostS.SetValue(i, host);
                        devS.SetValue(i, device);
                    }
                }
                Store(stagingBase, int64_t(row) * topk + base, io, n);
                if (handoff) {
                    Store(d.pointers[10], int64_t(row) * topk + base, hostS, n);
                    Store(d.pointers[9], int64_t(row) * int64_t(d.geometry[18]) + base, devS, n);
                }
            }
        }
        if (!references || error) {
            Publish(true);
            return;
        }
        // Stream hot tags with Ping-Pong double buffering (up to 2 x 8 KiB in
        // unused order[0..permWords)) to overlap MTE2 loads with scalar Lookup,
        // marking hits in a compact 1-bit bitmap above perm. Visiting slots in
        // ascending order guarantees the first hit recorded for a hash entry is
        // always the minimum slot ID while protecting duplicate copies.
        const int32_t hitBitmapWords = (hot + 255) / 256 * 8;
        auto hitBitmap = order[permWords].ReinterpretCast<uint32_t>();
        for (int32_t w = 0; w < hitBitmapWords; ++w) hitBitmap.SetValue(w, uint32_t(0));
        GlobalTensor<int32_t> globalTags;
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[6]));
        const int32_t tagsChunk = permWords >= 4096 ? 2048 : (permWords >= 1024 ? 512 : kTile);
        LocalTensor<int32_t> tagBufs[2] = {
            permWords >= 1024 ? order[0] : io[0],
            permWords >= 1024 ? order[tagsChunk] : io[kTile],
        };
        const int32_t tagChunks = (hot + tagsChunk - 1) / tagsChunk;
        const int64_t tagRowBase = int64_t(state) * hot;
        static constexpr event_t kPingEv[2] = {EVENT_ID4, EVENT_ID5};
        int32_t uniqueHits = 0;
        Sync<HardEvent::S_MTE2>();
        {
            const int32_t c0 = hot < tagsChunk ? hot : tagsChunk;
            DataCopyPad(tagBufs[0], globalTags[tagRowBase],
                        DataCopyExtParams{1, uint32_t(c0 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(kPingEv[0]);
            for (int32_t c = 0; c < tagChunks; ++c) {
                const int32_t cur = c & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t base = c * tagsChunk;
                const int32_t count = hot - base < tagsChunk ? hot - base : tagsChunk;
                if (c + 1 < tagChunks) {
                    if (c >= 1) WaitFlag<HardEvent::S_MTE2>(kPingEv[nxt]);
                    const int32_t nbase = (c + 1) * tagsChunk;
                    const int32_t ncnt = hot - nbase < tagsChunk ? hot - nbase : tagsChunk;
                    DataCopyPad(tagBufs[nxt], globalTags[tagRowBase + nbase],
                                DataCopyExtParams{1, uint32_t(ncnt * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_S>(kPingEv[cur]);
                auto *curBufPtr = reinterpret_cast<__ubuf__ int32_t *>(tagBufs[cur].GetPhyAddr());
                auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
                auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
                auto *bmPtr = reinterpret_cast<__ubuf__ uint32_t *>(hitBitmap.GetPhyAddr());
                const int32_t hSize = hashSize;
                for (int32_t i = 0; i < count; ++i) {
                    const int32_t host = curBufPtr[i];
                    if (host >= 0) {
                        const int32_t h = LookupFind(host, keysPtr, hSize);
                        if (h >= 0) {
                            const int32_t slot = base + i;
                            bmPtr[slot >> 5] |= (uint32_t(1) << (slot & 31));
                            if (valuesPtr[h] < 0) {
                                valuesPtr[h] = int16_t(slot);
                                ++uniqueHits;
                            }
                        }
                    }
                }
                if (c + 2 < tagChunks) SetFlag<HardEvent::S_MTE2>(kPingEv[cur]);
            }
        }
        // LRU is oldest-first and always a permutation of the hot slots. Stream
        // LRU with 2 x 2 KiB Ping-Pong double buffers above hitBitmap and
        // partition into int16 perm[0..hot).
        auto perm = order.ReinterpretCast<int16_t>();
        GlobalTensor<int16_t> globalLru;
        globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]));
        constexpr int32_t kLruChunk = 1024;  // 2 KiB = 512 int32 words per Ping-Pong half
        const int32_t lruBufBase = permWords + hitBitmapWords;
        LocalTensor<int16_t> lruBufs[2] = {
            order[lruBufBase].ReinterpretCast<int16_t>(),
            order[lruBufBase + 512].ReinterpretCast<int16_t>(),
        };
        const int32_t lruChunks = (hot + kLruChunk - 1) / kLruChunk;
        const int64_t lruRowBase = int64_t(state) * hot;
        int32_t hits = 0, evictable = 0;
        Sync<HardEvent::S_MTE2>();
        {
            const int32_t c0 = hot < kLruChunk ? hot : kLruChunk;
            DataCopyPad(lruBufs[0], globalLru[lruRowBase],
                        DataCopyExtParams{1, uint32_t(c0 * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(kPingEv[0]);
            for (int32_t c = 0; c < lruChunks; ++c) {
                const int32_t cur = c & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t base = c * kLruChunk;
                const int32_t count = hot - base < kLruChunk ? hot - base : kLruChunk;
                if (c + 1 < lruChunks) {
                    if (c >= 1) WaitFlag<HardEvent::S_MTE2>(kPingEv[nxt]);
                    const int32_t nbase = (c + 1) * kLruChunk;
                    const int32_t ncnt = hot - nbase < kLruChunk ? hot - nbase : kLruChunk;
                    DataCopyPad(lruBufs[nxt], globalLru[lruRowBase + nbase],
                                DataCopyExtParams{1, uint32_t(ncnt * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_S>(kPingEv[cur]);
                if (!error) {
                    auto *curLruPtr = reinterpret_cast<const __ubuf__ int16_t *>(lruBufs[cur].GetPhyAddr());
                    auto *bmPtr = reinterpret_cast<const __ubuf__ uint32_t *>(hitBitmap.GetPhyAddr());
                    auto *permPtr = reinterpret_cast<__ubuf__ int16_t *>(perm.GetPhyAddr());
                    for (int32_t i = 0; i < count; ++i) {
                        const int32_t slot = int32_t(curLruPtr[i]);
                        if (slot < 0 || slot >= hot) { error = -1; break; }
                        const bool hit = (bmPtr[slot >> 5] & (uint32_t(1) << (slot & 31))) != 0;
                        permPtr[hit ? hits++ : hot - 1 - evictable++] = int16_t(slot);
                    }
                }
                if (c + 2 < lruChunks) SetFlag<HardEvent::S_MTE2>(kPingEv[cur]);
            }
        }
        if (error) { Publish(true); return; }
        // Every inserted distinct cold host started with values[h] = -1, and
        // uniqueHits counts the distinct hash entries matched during the tag
        // scan, so misses = uniqueCold - uniqueHits without rescanning keys[].
        misses = uniqueCold - uniqueHits;
        if (hits + misses > d.geometry[21] || hits + misses > hot) error = hits + misses;
        if (error) { Publish(true); return; }

        // The union pass already resolved every cold token, and a slot is
        // assigned on the first reference, so this pass emits the final
        // output/attention directly instead of leaving it to a third pass.
        // The miss mask keeps the old path: it needs the finished hash.
        const bool compact = d.geometry[23] != 0;
        const uint64_t hostOut = d.pointers[10];
        const uint64_t attentionOut = d.pointers[9];
        const int64_t attentionStride = d.geometry[18];
        const int32_t blockSpan = d.geometry[16];
        const int64_t attentionGap = d.geometry[19];
        const int64_t attentionCapacity = d.geometry[23];
        const bool emitFits = emitBase + 4 * kTile <= orderWords;
        const bool emitInline = !d.pointers[15] && emitFits;
        auto outTile = order[emitBase];
        auto hostTile = order[emitBase + kTile];
        auto rowOut = order[emitBase + 2 * kTile];
        auto tagStage = order[emitBase + 3 * kTile];
        int32_t tagSlots[kTagBatch];
        int32_t rank = 0, buffered = 0, tagCount = 0;
        const int64_t swapBase = int64_t(first) * topk;
        const bool bulkTagRmw = vecEmitGM && d.pointers[6] && d.pointers[12] && hot <= hashSize && misses > 128;
        if (vecEmitGM) {
            EmitHandoff(emitBase, vecEmitMask, vecEmitTagStage, bulkTagRmw);
            if (bulkTagRmw) {
                // High-miss path: keys[0..hashSize) is dead after EmitHandoff
                // (!d.pointers[15] guarantees Publish is not called). Patch the
                // entire hot-tag row in UB from swap_host + perm and write back
                // in one contiguous MTE3 transfer instead of thousands of 4B stores.
                GlobalTensor<int32_t> swapHostG;
                swapHostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[12]));
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(keys, globalTags[tagRowBase],
                            DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                constexpr int32_t kSwapChunk = 2 * kTile;
                for (int32_t r = 0; r < misses; r += kSwapChunk) {
                    const int32_t cnt = misses - r < kSwapChunk ? misses - r : kSwapChunk;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(io, swapHostG[swapBase + r],
                                DataCopyExtParams{1, uint32_t(cnt * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                    auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
                    auto *permPtr = reinterpret_cast<const __ubuf__ int16_t *>(perm.GetPhyAddr());
                    auto *ioPtr = reinterpret_cast<const __ubuf__ int32_t *>(io.GetPhyAddr());
                    for (int32_t i = 0; i < cnt; ++i) {
                        keysPtr[int32_t(permPtr[hot - 1 - (r + i)])] = ioPtr[i];
                    }
                }
                Store(d.pointers[6], tagRowBase, keys, uint32_t(hot));
            }
        } else {
            if (emitBase + 5 * kTile <= orderWords) PreloadHotBlocks(order[emitBase + 4 * kTile]);
            for (int32_t row = first; row < end; ++row) {
                int32_t count = 0, compactCount = 0;
                for (int32_t base = 0; base < topk; base += kTile) {
                    const int32_t extent = topk - base < kTile ? topk - base : kTile;
                    for (int32_t i = 0; i < extent; ++i) {
                        // A cached id is always a cold host; -1 means resident or
                        // invalid and needs no slot here.
                        const int32_t cached = Read<int32_t>(stagingBase, int64_t(row) * topk + base + i);
                        int32_t host = -1, device = -1;
                        if (cached >= 0) {
                            host = cached;
                            int32_t h = Lookup(host);
                            if (h >= 0) {
                                const int32_t assigned = values.GetValue(h);
                                if (assigned < 0) {
                                    int32_t slot = perm.GetValue(hot - 1 - rank);
                                    const int32_t physical = Physical(slot);
                                    values.SetValue(h, int16_t(slot));
                                    keys.SetValue(h, kMissKey | host);
                                    tagStage.SetValue(tagCount * 8, host);
                                    tagSlots[tagCount++] = slot;
                                    if (tagCount == kTagBatch) FlushTags(globalTags, tagStage, tagSlots, tagCount);
                                    io.SetValue(buffered, host);
                                    io.SetValue(kTile + buffered, physical);
                                    ++rank;
                                    if (++buffered == kTile || rank == misses) {
                                        Store(d.pointers[12], swapBase + rank - buffered, io, buffered);
                                        Store(d.pointers[13], swapBase + rank - buffered, io[kTile], buffered);
                                        buffered = 0;
                                    }
                                    device = physical;
                                } else {
                                    device = Physical(assigned);
                                }
                            }
                        } else if (emitInline) {
                            // Resident or invalid: only this token still needs the
                            // page tables.
                            Translate(Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i), host, device);
                        }
                        if (emitInline) {
                            outTile.SetValue(i, device);
                            hostTile.SetValue(i, host);
                            count += device >= 0;
                        }
                    }
                    if (!emitInline) continue;
                    Store(d.pointers[8], int64_t(row) * topk + base, outTile, extent);
                    Store(hostOut, int64_t(row) * topk + base, hostTile, extent);
                    if (attentionOut) {
                        int32_t kept = 0;
                        for (int32_t i = 0; i < extent; ++i) {
                            int32_t device = outTile.GetValue(i);
                            int64_t mapped = device < 0 ? -1 :
                                int64_t(device / blockSpan) * attentionGap + device % blockSpan;
                            if (!compact) outTile.SetValue(i, mapped);
                            else if (mapped >= 0 && mapped < attentionCapacity) outTile.SetValue(kept++, mapped);
                        }
                        if (compact) {
                            Store(attentionOut, int64_t(row) * attentionStride + compactCount, outTile, kept);
                            compactCount += kept;
                        } else {
                            Store(attentionOut, int64_t(row) * attentionStride + base, outTile, extent);
                        }
                    }
                }
                if (!emitInline) continue;
                if (compact) {
                    for (int32_t i = 0; i < kTile; ++i) outTile.SetValue(i, -1);
                    for (int32_t base = compactCount; base < topk; base += kTile) {
                        int32_t extent = topk - base < kTile ? topk - base : kTile;
                        Store(attentionOut, int64_t(row) * attentionStride + base, outTile, extent);
                    }
                    count = compactCount;
                }
                // io[] may still hold buffered swap rows, so the per-row scalars
                // use their own scratch slot.
                rowOut.SetValue(0, count);
                Store(d.pointers[11], int64_t(row) * d.geometry[20], rowOut, 1);
                int32_t swaps = misses - (row - first) * topk;
                swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
                rowOut.SetValue(0, swaps);
                Store(d.pointers[14], row, rowOut, 1);
                for (int32_t i = 0; i < 8; ++i) rowOut.SetValue(i, 0);
                if (row == first) {
                    rowOut.SetValue(0, error);
                    rowOut.SetValue(1, error ? 0 : references - misses);
                    rowOut.SetValue(2, error ? 0 : misses);
                }
                Store(d.pointers[17], int64_t(row) * 8, rowOut, 8);
            }
            FlushTags(globalTags, tagStage, tagSlots, tagCount);
            hotBlkCached = false;
        }
        int32_t remaining = hot - hits - misses;
        // Write back globalLru using 2 x 4 KiB Ping-Pong buffers above perm[]
        // (order[permWords .. permWords + 2048), always <= 10 * kTile).
        constexpr int32_t kLruOutChunk = 2048;  // 4 KiB = 1024 int32 words
        LocalTensor<int16_t> lruOutBufs[2] = {
            order[permWords].ReinterpretCast<int16_t>(),
            order[permWords + 1024].ReinterpretCast<int16_t>(),
        };
        bool lruBusy[2] = {false, false};
        int32_t lruBufIdx = 0;
        const int32_t remPlusMiss = remaining + misses;
        for (int32_t base = 0; base < hot; base += kLruOutChunk) {
            const int32_t count = hot - base < kLruOutChunk ? hot - base : kLruOutChunk;
            if (lruBusy[lruBufIdx]) {
                WaitFlag<HardEvent::MTE3_S>(kPingEv[lruBufIdx]);
                lruBusy[lruBufIdx] = false;
            }
            auto lruOut = lruOutBufs[lruBufIdx];
            auto *lruOutPtr = reinterpret_cast<__ubuf__ int16_t *>(lruOut.GetPhyAddr());
            auto *permPtr = reinterpret_cast<const __ubuf__ int16_t *>(perm.GetPhyAddr());
            const int32_t endP = base + count;
            // Split the 3-way permutation into branchless linear segments.
            int32_t segEnd = endP < remaining ? endP : remaining;
            for (int32_t p = base; p < segEnd; ++p) {
                lruOutPtr[p - base] = permPtr[hot - 1 - misses - p];
            }
            int32_t s2Start = base > remaining ? base : remaining;
            int32_t s2End = endP < remPlusMiss ? endP : remPlusMiss;
            for (int32_t p = s2Start; p < s2End; ++p) {
                lruOutPtr[p - base] = permPtr[hot - 1 - (p - remaining)];
            }
            int32_t s3Start = base > remPlusMiss ? base : remPlusMiss;
            for (int32_t p = s3Start; p < endP; ++p) {
                lruOutPtr[p - base] = permPtr[p - remPlusMiss];
            }
            if (d.pointers[7]) {
                SetFlag<HardEvent::S_MTE3>(kPingEv[lruBufIdx]);
                WaitFlag<HardEvent::S_MTE3>(kPingEv[lruBufIdx]);
                DataCopyPad(globalLru[lruRowBase + base], lruOut,
                            DataCopyExtParams{1, uint32_t(count * sizeof(int16_t)), 0, 0, 0});
                SetFlag<HardEvent::MTE3_S>(kPingEv[lruBufIdx]);
                lruBusy[lruBufIdx] = true;
                lruBufIdx ^= 1;
            }
        }
        for (int32_t b = 0; b < 2; ++b) {
            if (lruBusy[b]) {
                WaitFlag<HardEvent::MTE3_S>(kPingEv[b]);
                lruBusy[b] = false;
            }
        }
        if (!emitInline && !vecEmitGM) Publish(true);
    }

    __aicore__ inline void Publish(bool valid)
    {
        // Recompute translations; never read another program's output or
        // scalar-cache data that has just been updated by MTE3. Descriptor
        // fields are hoisted into locals: the compiler cannot prove the
        // opaque UB tensor ops do not alias the descriptor, so every d.*
        // access would otherwise re-load UB inside the hot loop.
        const bool compact = d.geometry[23] != 0;
        const uint64_t logicalBase = d.pointers[0];
        const int64_t logicalStride = d.geometry[4];
        const uint64_t deviceOut = d.pointers[8];
        const uint64_t stagingBase = d.pointers[8];
        const uint64_t hostOut = d.pointers[10];
        const uint64_t attentionOut = d.pointers[9];
        const int64_t attentionStride = d.geometry[18];
        const int32_t blockSpan = d.geometry[16];
        const int64_t attentionGap = d.geometry[19];
        const int64_t attentionCapacity = d.geometry[23];
        const uint64_t maskOut = d.pointers[15];
        const bool byteMask = d.geometry[24] != 0;
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                int32_t extent = topk - base < kTile ? topk - base : kTile;
                for (int32_t i = 0; i < extent; ++i) {
                    int32_t host = -1, device = -1;
                    if (valid) {
                        const int32_t cached = !error ? Read<int32_t>(stagingBase, int64_t(row) * topk + base + i) : -1;
                        if (cached >= 0) host = cached;
                        else {
                            Translate(Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i), host,
                                      device);
                        }
                    }
                    io.SetValue(kTile + i, host);
                    if (valid && !error && device < 0 && host >= 0) {
                        int32_t h = Lookup(host);
                        int32_t assigned = h >= 0 ? values.GetValue(h) : -1;
                        device = assigned >= 0 ? Physical(assigned) : -1;
                    }
                    if (error) device = -1;
                    io.SetValue(i, device);
                    count += device >= 0;
                }
                Store(deviceOut, int64_t(row) * topk + base, io, extent);
                Store(hostOut, int64_t(row) * topk + base, io[kTile], extent);
                if (attentionOut) {
                    int32_t kept = 0;
                    for (int32_t i = 0; i < extent; ++i) {
                        int32_t device = io.GetValue(i);
                        int64_t mapped = device < 0 ? -1 :
                            int64_t(device / blockSpan) * attentionGap + device % blockSpan;
                        if (!compact) io.SetValue(i, mapped);
                        else if (mapped >= 0 && mapped < attentionCapacity) io.SetValue(kept++, mapped);
                    }
                    if (compact) {
                        // Keep order and duplicates; only Attention is compacted.
                        // Virtual indices and the refill plan retain their ABI.
                        Store(attentionOut, int64_t(row) * attentionStride + compactCount, io, kept);
                        compactCount += kept;
                    } else {
                        Store(attentionOut, int64_t(row) * attentionStride + base, io, extent);
                    }
                }
                // The Core compact plan is the primary interface. Optional
                // masks identify only the first occurrence of each miss.
                if (maskOut) {
                    for (int32_t i = 0; i < extent; ++i) {
                        int32_t host = io.GetValue(kTile + i);
                        int32_t h = valid && !error && host >= 0 ? Lookup(host) : -1;
                        bool miss = h >= 0 && (keys.GetValue(h) & kMissKey) != 0;
                        // Repeated references must not submit duplicate copies.
                        if (miss) {
                            for (int32_t earlier = first; earlier <= row && miss; ++earlier) {
                                int32_t limit = earlier == row ? base + i : topk;
                                for (int32_t col = 0; col < limit; ++col) {
                                    int32_t oldHost, oldDevice;
                                    Translate(Read<int32_t>(logicalBase, int64_t(earlier) * logicalStride + col), oldHost, oldDevice);
                                    if (oldDevice < 0 && oldHost == host) { miss = false; break; }
                                }
                            }
                        }
                        if (byteMask) io.ReinterpretCast<uint8_t>().SetValue(i, uint8_t(miss));
                        else io.SetValue(i, int32_t(miss));
                    }
                    if (byteMask) Store(maskOut, int64_t(row) * topk + base, io.ReinterpretCast<uint8_t>(), extent);
                    else Store(maskOut, int64_t(row) * topk + base, io, extent);
                }
            }
            if (compact) {
                for (int32_t i = 0; i < kTile; ++i) io.SetValue(i, -1);
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    int32_t extent = topk - base < kTile ? topk - base : kTile;
                    Store(attentionOut, int64_t(row) * attentionStride + base, io, extent);
                }
                count = compactCount;
            }
            Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            Scalar(d.pointers[14], row, error ? 0 : swaps);
            for (int32_t i = 0; i < 8; ++i) io.SetValue(i, 0);
            if (row == first) {
                io.SetValue(0, error);
                io.SetValue(1, error ? 0 : references - misses);
                io.SetValue(2, error ? 0 : misses);
            }
            Store(d.pointers[17], int64_t(row) * 8, io, 8);
        }
    }

private:
    const HiSparseArch22Descriptor &d;
    int32_t rows, topk, hot, hashSize, permWords, orderWords, valuesBytes;
    int32_t first = 0, end = 0, request = -1, state = -1;
    int32_t references = 0, uniqueCold = 0, misses = 0, error = 0;
    bool hotBlkCached = false;
    // Last valid page/block-table entries cached by Translate/Physical.
    int32_t reqCol = -1, reqPage = 0, stCol = -1, stPage = 0, blkCol = -1, blkPage = 0;
    TBuf<TPosition::VECCALC> keysBuffer, valuesBuffer, orderBuffer, ioBuffer;
    LocalTensor<int32_t> keys, order, io, hotBlkCache;
    LocalTensor<int16_t> values;
};

}  // namespace
