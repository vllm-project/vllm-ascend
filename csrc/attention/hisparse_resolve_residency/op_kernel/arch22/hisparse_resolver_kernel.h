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
    uint64_t pointers[20];
    uint64_t geometry[28];
    uint64_t ages;
    uint64_t pendingAge;
    uint32_t probationAge;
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

// Aligned 64-bit UB int16 copy (4 int16s per load/store, ~4x fewer scalar UB accesses).
__aicore__ inline void CopyInt16Fast(__ubuf__ int16_t * __restrict__ dst,
                                     const __ubuf__ int16_t * __restrict__ src,
                                     int32_t cnt)
{
    int32_t i = 0;
    while (i < cnt && (reinterpret_cast<uintptr_t>(dst + i) & 7U) != 0U) {
        dst[i] = src[i];
        ++i;
    }
    int32_t rem = cnt - i;
    if (rem >= 8) {
        auto *d64 = reinterpret_cast<__ubuf__ uint64_t *>(dst + i);
        const uintptr_t sAddr = reinterpret_cast<uintptr_t>(src + i);
        const uint32_t sOff = static_cast<uint32_t>((sAddr & 7U) >> 1);
        if (sOff == 0U) {
            const auto *s64 = reinterpret_cast<const __ubuf__ uint64_t *>(sAddr);
            const int32_t n64 = rem >> 2;
            for (int32_t j = 0; j < n64; ++j) d64[j] = s64[j];
            i += n64 << 2;
        } else {
            const auto *s64 = reinterpret_cast<const __ubuf__ uint64_t *>(sAddr & ~uintptr_t(7U));
            const uint32_t shR = sOff << 4;
            const uint32_t shL = 64U - shR;
            // Stop while at least 4 int16s remain after s64[j+1] so we never read past src + cnt.
            const int32_t n64 = (rem - 4) >> 2;
            uint64_t cur = s64[0];
            for (int32_t j = 0; j < n64; ++j) {
                const uint64_t nxt = s64[j + 1];
                d64[j] = (cur >> shR) | (nxt << shL);
                cur = nxt;
            }
            i += n64 << 2;
        }
    }
    while (i < cnt) {
        dst[i] = src[i];
        ++i;
    }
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
        uint64_t orderWordsU64 = resolver_arch22_order_words(uint64_t(hot), d.ages != 0);
        if (d.geometry[25] != 0) {
            constexpr uint64_t kCoopMinOrderWords = 9ULL * 1024ULL;
            if (orderWordsU64 < kCoopMinOrderWords) orderWordsU64 = kCoopMinOrderWords;
        }
        orderWords = int32_t(orderWordsU64);
        valuesBytes = int32_t(resolver_arch22_values_bytes(uint64_t(hot), uint64_t(hashSize)));
        const uint64_t keysBytes = resolver_arch22_align(uint64_t(hashSize) * sizeof(int32_t));
        const uint64_t orderBytes = orderWordsU64 * sizeof(int32_t);
        const uint64_t usedBytes = keysBytes + uint64_t(valuesBytes) + orderBytes +
                                   uint64_t(2 * kTile * sizeof(int32_t)) + kResolverDescriptorBytes;
        constexpr uint64_t kArch22SafeUbBudget = 196608ULL - kResolverArch22ReserveBytes;  // 180224 bytes
        const uint64_t availExtra = usedBytes < kArch22SafeUbBudget ? ((kArch22SafeUbBudget - usedBytes) & ~255ULL) : 0ULL;
        extraWords = int32_t(availExtra / sizeof(int32_t));
        pipe.InitBuffer(keysBuffer, uint32_t(keysBytes));
        pipe.InitBuffer(valuesBuffer, uint32_t(valuesBytes));
        pipe.InitBuffer(orderBuffer, uint32_t(orderBytes));
        pipe.InitBuffer(ioBuffer, 2 * kTile * sizeof(int32_t));
        if (extraWords > 0) {
            pipe.InitBuffer(extraBuffer, uint32_t(extraWords * sizeof(int32_t)));
            extra = extraBuffer.Get<int32_t>();
        }
        keys = keysBuffer.Get<int32_t>();
        values = valuesBuffer.Get<int16_t>();
        order = orderBuffer.Get<int32_t>();
        io = ioBuffer.Get<int32_t>();
        useVecHash = (d.geometry[3] <= (1ULL << 24)) && hashSize >= 2 && hashSize <= 32768;
        if (useVecHash) {
            uint32_t hPow2 = 1U;
            uint32_t hBits = 0U;
            while (hPow2 < uint32_t(hashSize)) {
                hPow2 <<= 1;
                ++hBits;
            }
            hashMask = hPow2 - 1U;
            hashKeepShift = 32U - hBits;
            isPow2Hash = (hPow2 == uint32_t(hashSize));
        } else {
            isPow2Hash = false;
        }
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
                if (page > 0) {
                    const int64_t host64 = int64_t(page) * int64_t(tokenSpan) + int64_t(token % tokenSpan);
                    host = (host64 >= 0 && host64 < int64_t(d.geometry[3])) ? int32_t(host64) : -1;
                } else {
                    host = -1;
                }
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
                    if (resident >= 0 && int64_t(resident) != int64_t(d.geometry[15])) {
                        const int64_t dev64 = int64_t(resident) * int64_t(residentSpan) + int64_t(token % residentSpan);
                        device = (dev64 >= 0 && dev64 <= int64_t(INT32_MAX)) ? int32_t(dev64) : -1;
                    } else {
                        device = -1;
                    }
                }
            }
        }
        if (host < 0 || int64_t(host) >= int64_t(d.geometry[3])) host = -1;
    }

    __aicore__ inline int32_t HashSlot(int32_t host, int32_t size) const
    {
        if (useVecHash) {
            const uint32_t u = uint32_t(host);
            const uint32_t mixed = (u & 4095U) * 26543U + (u >> 12) * 40507U;
            if (isPow2Hash) return int32_t(mixed & hashMask);
            return int32_t(((mixed & 32767U) * uint32_t(size)) >> 15);
        }
        const uint32_t mixed = uint32_t(host) * 2654435761U;
        return int32_t((uint64_t(mixed) * uint32_t(size)) >> 32);
    }

    __aicore__ inline int32_t LookupFindAt(int32_t host, int32_t h,
                                           const __ubuf__ int32_t * __restrict__ keysPtr, int32_t size) const
    {
        if (isPow2Hash) {
            const int32_t mask = int32_t(hashMask);
            for (int32_t probe = 0; probe < size; ++probe) {
                const int32_t key = keysPtr[h];
                if (key == host) return h;
                if (key == -1) return -1;
                h = (h + 1) & mask;
            }
            return -1;
        }
        for (int32_t probe = 0; probe < size; ++probe) {
            const int32_t key = keysPtr[h];
            if (key == host) return h;
            if (key == -1) return -1;
            if (++h == size) h = 0;
        }
        return -1;
    }

    // In-place 4x software-pipelined batch insert on h0Ptr (updates h0Ptr[i] ONLY on collisions ->
    // zero output UB stores on the ~94% collision-free Row 0 fast path!).
    __aicore__ inline void ComputeHashVec(
        LocalTensor<int32_t> &h0, const LocalTensor<int32_t> &safeHost,
        LocalTensor<int32_t> &tA, LocalTensor<int32_t> &tB, int32_t n) const
    {
        ShiftRight(tB.ReinterpretCast<uint32_t>(), safeHost.ReinterpretCast<uint32_t>(), uint32_t(12), n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(tA.ReinterpretCast<uint32_t>(), tB.ReinterpretCast<uint32_t>(), uint32_t(12), n);
        PipeBarrier<PIPE_V>();
        Sub(tA, safeHost, tA, n);
        Muls(tB, tB, int32_t(40507), n);
        PipeBarrier<PIPE_V>();
        Muls(tA, tA, int32_t(26543), n);
        PipeBarrier<PIPE_V>();
        Add(h0, tA, tB, n);
        PipeBarrier<PIPE_V>();
        if (isPow2Hash) {
            ShiftLeft(h0.ReinterpretCast<uint32_t>(), h0.ReinterpretCast<uint32_t>(), hashKeepShift, n);
            PipeBarrier<PIPE_V>();
            ShiftRight(h0.ReinterpretCast<uint32_t>(), h0.ReinterpretCast<uint32_t>(), hashKeepShift, n);
            PipeBarrier<PIPE_V>();
        } else {
            ShiftLeft(h0.ReinterpretCast<uint32_t>(), h0.ReinterpretCast<uint32_t>(), uint32_t(17), n);
            PipeBarrier<PIPE_V>();
            ShiftRight(h0.ReinterpretCast<uint32_t>(), h0.ReinterpretCast<uint32_t>(), uint32_t(17), n);
            PipeBarrier<PIPE_V>();
            Muls(h0, h0, hashSize, n);
            PipeBarrier<PIPE_V>();
            ShiftRight(h0.ReinterpretCast<uint32_t>(), h0.ReinterpretCast<uint32_t>(), uint32_t(15), n);
            PipeBarrier<PIPE_V>();
        }
    }

    // =========================================================================
    // Shared single-tile vector primitives used by BOTH single-core
    // (ProcessSingleGroup) and multi-core (ProcessCooperative) paths so index
    // translation, overflow checks, 2-probe hashing, LRU partitioning, and
    // compact attention mapping stay a single source of truth.
    // =========================================================================

    // Overflow-safe block-128 page-table translation for a tile of `n` (multiple
    // of 64) tokens. Requires hostRows <= 2^24 and nullBlock < 2^24 (exact fp32).
    __aicore__ inline void TranslateBlock128TileVec(
        LocalTensor<int32_t> hostOut,
        LocalTensor<int32_t> devOut,
        LocalTensor<int32_t> srcPages,
        LocalTensor<int32_t> resPages,
        LocalTensor<int32_t> colByte,
        LocalTensor<int32_t> offset,
        LocalTensor<int32_t> lower,
        LocalTensor<float> floats,
        LocalTensor<uint8_t> vHostMask,
        LocalTensor<uint8_t> vMask,
        LocalTensor<uint8_t> vTmpMask,
        int32_t hostRowsLim,
        int32_t maxSrcPage,
        int32_t nullBlock,
        int32_t n)
    {
        const int32_t maskHalf = n / 16;
        Gather(hostOut, srcPages, colByte.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        Gather(devOut, resPages, colByte.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();

        // Host: 0 < page < maxSrcPage, page * 128 + offset < hostRowsLim, in-range token.
        Cast(floats, hostOut, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GT, n);
        CompareScalar(vTmpMask, floats, float(maxSrcPage), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vTmpMask.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vHostMask.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        ShiftLeft(hostOut.ReinterpretCast<uint32_t>(), hostOut.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Add(hostOut, hostOut, offset, n);
        PipeBarrier<PIPE_V>();
        Select(hostOut.ReinterpretCast<float>(), vMask, hostOut.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Cast(floats, hostOut, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vTmpMask, floats, float(hostRowsLim), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        Select(hostOut.ReinterpretCast<float>(), vTmpMask, hostOut.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();

        // Device: 0 <= resident <= INT32_MAX/128, resident != nullBlock, in-range token.
        Cast(floats, devOut, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GE, n);
        CompareScalar(vTmpMask, floats, float(nullBlock), CMPMODE::NE, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vTmpMask.ReinterpretCast<uint16_t>(), maskHalf);
        CompareScalar(vTmpMask, floats, float(INT32_MAX / 128), CMPMODE::LE, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vTmpMask.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vHostMask.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        ShiftLeft(devOut.ReinterpretCast<uint32_t>(), devOut.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Add(devOut, devOut, offset, n);
        PipeBarrier<PIPE_V>();
        Select(devOut.ReinterpretCast<float>(), vMask, devOut.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
    }

    // Shared 2-probe hash lookup for cold-token union (probes keys[h0] and keys[(h0+1)%hashSize]).
    __aicore__ inline uint64_t VecHash2ProbeCold(
        LocalTensor<int32_t> tSafe,
        LocalTensor<int32_t> tA,
        LocalTensor<int32_t> tB,
        LocalTensor<int32_t> tH0,
        LocalTensor<int32_t> tK0,
        LocalTensor<int32_t> tH1,
        LocalTensor<int32_t> tTmp1,
        LocalTensor<int32_t> tTmp2,
        LocalTensor<float> floats,
        LocalTensor<float> fSafe,
        LocalTensor<int32_t> zeros,
        LocalTensor<uint8_t> vCold,
        LocalTensor<uint8_t> vHit0,
        LocalTensor<uint8_t> vMiss0,
        LocalTensor<uint8_t> vTmpM,
        const GatherMaskParams &params,
        int32_t n)
    {
        const int32_t hSize = hashSize;
        const int32_t maskHalf = n / 16;

        ComputeHashVec(tH0, tSafe, tA, tB, n);
        ShiftLeft(tA.ReinterpretCast<uint32_t>(), tH0.ReinterpretCast<uint32_t>(), uint32_t(2), n);
        PipeBarrier<PIPE_V>();
        Gather(tK0, keys, tA.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();
        Cast(fSafe, tSafe, RoundMode::CAST_NONE, n);
        Cast(floats, tK0, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Compare(vHit0, floats, fSafe, CMPMODE::EQ, n);
        PipeBarrier<PIPE_V>();
        And(vHit0.ReinterpretCast<uint16_t>(), vHit0.ReinterpretCast<uint16_t>(),
            vCold.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        Not(vMiss0.ReinterpretCast<uint16_t>(), vHit0.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        And(vMiss0.ReinterpretCast<uint16_t>(), vMiss0.ReinterpretCast<uint16_t>(),
            vCold.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        uint64_t missCnt = 0;
        GatherMask(tTmp2, tSafe, vMiss0.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, missCnt);
        PipeBarrier<PIPE_V>();

        if (missCnt > 0) {
            Adds(tH1, tH0, int32_t(1), n);
            PipeBarrier<PIPE_V>();
            if (isPow2Hash) {
                Duplicate(tTmp1, int32_t(hashMask), n);
                PipeBarrier<PIPE_V>();
                And(tH1.ReinterpretCast<uint16_t>(), tH1.ReinterpretCast<uint16_t>(),
                    tTmp1.ReinterpretCast<uint16_t>(), n * 2);
                PipeBarrier<PIPE_V>();
            } else {
                Cast(floats, tH1, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(vTmpM, floats, float(hSize), CMPMODE::LT, n);
                PipeBarrier<PIPE_V>();
                Select(tH1.ReinterpretCast<float>(), vTmpM, tH1.ReinterpretCast<float>(),
                       zeros.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
            }
            ShiftLeft(tA.ReinterpretCast<uint32_t>(), tH1.ReinterpretCast<uint32_t>(), uint32_t(2), n);
            PipeBarrier<PIPE_V>();
            Gather(tK0, keys, tA.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
            PipeBarrier<PIPE_V>();
            Cast(floats, tK0, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Compare(vTmpM, floats, fSafe, CMPMODE::EQ, n);
            PipeBarrier<PIPE_V>();
            And(vTmpM.ReinterpretCast<uint16_t>(), vTmpM.ReinterpretCast<uint16_t>(),
                vMiss0.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            Select(tH0.ReinterpretCast<float>(), vTmpM, tH1.ReinterpretCast<float>(),
                   tH0.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            Or(vHit0.ReinterpretCast<uint16_t>(), vHit0.ReinterpretCast<uint16_t>(),
               vTmpM.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            Not(vMiss0.ReinterpretCast<uint16_t>(), vHit0.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            And(vMiss0.ReinterpretCast<uint16_t>(), vMiss0.ReinterpretCast<uint16_t>(),
                vCold.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            GatherMask(tTmp2, tSafe, vMiss0.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, missCnt);
            PipeBarrier<PIPE_V>();
        }
        return missCnt;
    }

    // Shared 2-probe hash lookup for hot-tag scanning (both single-core and multi-core).
    // Requires hostRows <= 2^24 (exact fp32).
    __aicore__ inline uint64_t VecHash2ProbeTags(
        LocalTensor<int32_t> tSafe,
        LocalTensor<int32_t> tA,
        LocalTensor<int32_t> tB,
        LocalTensor<int32_t> tH0,
        LocalTensor<int32_t> tK0,
        LocalTensor<int32_t> tH1,
        LocalTensor<int32_t> tTmp1,
        LocalTensor<int32_t> collOutBuf,
        LocalTensor<float> floats,
        LocalTensor<float> fSafe,
        LocalTensor<int32_t> tZeros,
        LocalTensor<uint8_t> vPosMask,
        LocalTensor<uint8_t> vExact0,
        LocalTensor<uint8_t> vColl0,
        LocalTensor<uint8_t> vExact1,
        LocalTensor<uint8_t> vColl1,
        LocalTensor<uint8_t> vTmpMask,
        const GatherMaskParams &gParams,
        int32_t n)
    {
        const int32_t hSize = hashSize;
        const int32_t maskHalf = n / 16;

        ComputeHashVec(tH0, tSafe, tA, tB, n);
        ShiftLeft(tA.ReinterpretCast<uint32_t>(), tH0.ReinterpretCast<uint32_t>(), uint32_t(2), n);
        PipeBarrier<PIPE_V>();
        Gather(tK0, keys, tA.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();
        Cast(fSafe, tSafe, RoundMode::CAST_NONE, n);
        Cast(floats, tK0, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Compare(vExact0, floats, fSafe, CMPMODE::EQ, n);
        CompareScalar(vTmpMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        And(vExact0.ReinterpretCast<uint16_t>(), vExact0.ReinterpretCast<uint16_t>(),
            vPosMask.ReinterpretCast<uint16_t>(), maskHalf);
        And(vColl0.ReinterpretCast<uint16_t>(), vTmpMask.ReinterpretCast<uint16_t>(),
            vPosMask.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        Not(vTmpMask.ReinterpretCast<uint16_t>(), vExact0.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();
        And(vColl0.ReinterpretCast<uint16_t>(), vColl0.ReinterpretCast<uint16_t>(),
            vTmpMask.ReinterpretCast<uint16_t>(), maskHalf);
        PipeBarrier<PIPE_V>();

        uint64_t coll0Cnt = 0;
        GatherMask(tTmp1, tSafe, vColl0.ReinterpretCast<uint32_t>(), true, uint32_t(n), gParams, coll0Cnt);
        PipeBarrier<PIPE_V>();
        uint64_t coll1Cnt = 0;
        if (coll0Cnt > 0) {
            Adds(tH1, tH0, int32_t(1), n);
            PipeBarrier<PIPE_V>();
            if (isPow2Hash) {
                Duplicate(tTmp1, int32_t(hashMask), n);
                PipeBarrier<PIPE_V>();
                And(tH1.ReinterpretCast<uint16_t>(), tH1.ReinterpretCast<uint16_t>(),
                    tTmp1.ReinterpretCast<uint16_t>(), n * 2);
                PipeBarrier<PIPE_V>();
            } else {
                Cast(floats, tH1, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(vTmpMask, floats, float(hSize), CMPMODE::LT, n);
                PipeBarrier<PIPE_V>();
                Select(tH1.ReinterpretCast<float>(), vTmpMask, tH1.ReinterpretCast<float>(),
                       tZeros.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
            }
            ShiftLeft(tA.ReinterpretCast<uint32_t>(), tH1.ReinterpretCast<uint32_t>(), uint32_t(2), n);
            PipeBarrier<PIPE_V>();
            Gather(tK0, keys, tA.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
            PipeBarrier<PIPE_V>();
            Cast(floats, tK0, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Compare(vExact1, floats, fSafe, CMPMODE::EQ, n);
            CompareScalar(vTmpMask, floats, 0.0f, CMPMODE::GE, n);
            PipeBarrier<PIPE_V>();
            And(vExact1.ReinterpretCast<uint16_t>(), vExact1.ReinterpretCast<uint16_t>(),
                vColl0.ReinterpretCast<uint16_t>(), maskHalf);
            And(vColl1.ReinterpretCast<uint16_t>(), vTmpMask.ReinterpretCast<uint16_t>(),
                vColl0.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            Not(vTmpMask.ReinterpretCast<uint16_t>(), vExact1.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            And(vColl1.ReinterpretCast<uint16_t>(), vColl1.ReinterpretCast<uint16_t>(),
                vTmpMask.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            Select(tH0.ReinterpretCast<float>(), vExact1, tH1.ReinterpretCast<float>(),
                   tH0.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            Or(vExact0.ReinterpretCast<uint16_t>(), vExact0.ReinterpretCast<uint16_t>(),
               vExact1.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            GatherMask(collOutBuf, tSafe, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(n), gParams, coll1Cnt);
            PipeBarrier<PIPE_V>();
        }
        return coll1Cnt;
    }

    // Shared 512-slot PIPE_V LRU bitmap partition + running slot bounds check
    // (used by both single-core ProcessSingleGroup* and multi-core Step 3).
    __aicore__ inline void PartitionLru512Vec(
        LocalTensor<int16_t> curLru,
        LocalTensor<uint16_t> hitBitmap16,
        LocalTensor<uint16_t> bitLut16,
        LocalTensor<int32_t> slot32,
        LocalTensor<int32_t> tmp32,
        LocalTensor<int32_t> byteOff,
        LocalTensor<float> slotF,
        LocalTensor<uint16_t> w16,
        LocalTensor<uint16_t> b16,
        LocalTensor<uint16_t> hitOut16,
        LocalTensor<uint16_t> missOut16,
        LocalTensor<int16_t> minV,
        LocalTensor<int16_t> maxV,
        LocalTensor<uint8_t> hitMask,
        LocalTensor<uint8_t> missMask,
        const GatherMaskParams &gParams16,
        uint64_t &hitCnt,
        uint64_t &missCnt)
    {
        constexpr int32_t kChunk = 512;
        constexpr int32_t kMaskHalf = kChunk / 16;
        Min(minV, minV, curLru, kChunk);
        Max(maxV, maxV, curLru, kChunk);
        Cast(slotF, curLru, RoundMode::CAST_NONE, kChunk);
        PipeBarrier<PIPE_V>();
        Cast(slot32, slotF, RoundMode::CAST_RINT, kChunk);
        PipeBarrier<PIPE_V>();
        Mins(slot32, slot32, hot - 1, kChunk);
        PipeBarrier<PIPE_V>();
        Maxs(slot32, slot32, int32_t(0), kChunk);
        PipeBarrier<PIPE_V>();
        ShiftRight(tmp32.ReinterpretCast<uint32_t>(), slot32.ReinterpretCast<uint32_t>(), uint32_t(4), kChunk);
        PipeBarrier<PIPE_V>();
        ShiftLeft(byteOff.ReinterpretCast<uint32_t>(), tmp32.ReinterpretCast<uint32_t>(), uint32_t(1), kChunk);
        PipeBarrier<PIPE_V>();
        Gather(w16, hitBitmap16, byteOff.ReinterpretCast<uint32_t>(), 0, uint32_t(kChunk));
        ShiftLeft(tmp32.ReinterpretCast<uint32_t>(), tmp32.ReinterpretCast<uint32_t>(), uint32_t(4), kChunk);
        PipeBarrier<PIPE_V>();
        Sub(tmp32, slot32, tmp32, kChunk);
        PipeBarrier<PIPE_V>();
        ShiftLeft(byteOff.ReinterpretCast<uint32_t>(), tmp32.ReinterpretCast<uint32_t>(), uint32_t(1), kChunk);
        PipeBarrier<PIPE_V>();
        Gather(b16, bitLut16, byteOff.ReinterpretCast<uint32_t>(), 0, uint32_t(kChunk));
        PipeBarrier<PIPE_V>();
        And(w16, w16, b16, kChunk);
        PipeBarrier<PIPE_V>();
        Cast(slotF, w16.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, kChunk);
        PipeBarrier<PIPE_V>();
        CompareScalar(hitMask, slotF, 0.0f, CMPMODE::NE, kChunk);
        PipeBarrier<PIPE_V>();
        Not(missMask.ReinterpretCast<uint16_t>(), hitMask.ReinterpretCast<uint16_t>(), kMaskHalf);
        PipeBarrier<PIPE_V>();

        hitCnt = 0;
        missCnt = 0;
        GatherMask(hitOut16, curLru.ReinterpretCast<uint16_t>(), hitMask.ReinterpretCast<uint16_t>(),
                   true, uint32_t(kChunk), gParams16, hitCnt);
        GatherMask(missOut16, curLru.ReinterpretCast<uint16_t>(), missMask.ReinterpretCast<uint16_t>(),
                   true, uint32_t(kChunk), gParams16, missCnt);
        PipeBarrier<PIPE_V>();
    }

    // Shared PIPE_V reduction check for running 512-lane [minV, maxV] bounds from PartitionLru512Vec.
    // Returns true iff every observed LRU slot lies strictly within [0, hot).
    __aicore__ inline bool ValidateLruMinMax512Vec(
        LocalTensor<int16_t> minV,
        LocalTensor<int16_t> maxV,
        LocalTensor<float> slotF,
        LocalTensor<int32_t> work32)
    {
        constexpr int32_t kChunk = 512;
        Cast(slotF, minV, RoundMode::CAST_NONE, kChunk);
        PipeBarrier<PIPE_V>();
        ReduceMin(slotF, slotF, work32.ReinterpretCast<float>(), kChunk, false);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        const float minSlotF = slotF.GetValue(0);
        Sync<HardEvent::S_V>();
        Cast(slotF, maxV, RoundMode::CAST_NONE, kChunk);
        PipeBarrier<PIPE_V>();
        ReduceMax(slotF, slotF, work32.ReinterpretCast<float>(), kChunk, false);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        const float maxSlotF = slotF.GetValue(0);
        return (minSlotF >= 0.0f) && (maxSlotF < float(hot));
    }

    // Shared PIPE_V device-to-attention mapping for a tile of `n` (multiple of 64)
    // physical indices. Supports both compact and non-compact modes.
    __aicore__ inline int32_t MapAttentionTileVec(
        LocalTensor<int32_t> outBuf,
        LocalTensor<int32_t> curDev,
        LocalTensor<int32_t> pageBuf,
        LocalTensor<int32_t> mappedBuf,
        LocalTensor<int32_t> scratch,
        LocalTensor<int32_t> zeros,
        LocalTensor<int32_t> minusOne,
        LocalTensor<uint8_t> vMask,
        LocalTensor<uint8_t> vCapMask,
        const GatherMaskParams &params,
        bool compact,
        int32_t gap,
        int32_t maxValidPage,
        int32_t attentionCapacity,
        int32_t n)
    {
        const int32_t maskHalf = n / 16;
        Cast(scratch.ReinterpretCast<float>(), curDev, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, scratch.ReinterpretCast<float>(), 0.0f, CMPMODE::GE, n);
        Max(pageBuf, curDev, zeros, n);
        PipeBarrier<PIPE_V>();
        ShiftRight(pageBuf.ReinterpretCast<uint32_t>(), pageBuf.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        if (compact) {
            Adds(scratch, pageBuf, -maxValidPage, n);
            PipeBarrier<PIPE_V>();
            Cast(scratch.ReinterpretCast<float>(), scratch, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(vCapMask, scratch.ReinterpretCast<float>(), 0.0f, CMPMODE::LT, n);
            PipeBarrier<PIPE_V>();
            And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
                vCapMask.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            Select(pageBuf.ReinterpretCast<float>(), vMask, pageBuf.ReinterpretCast<float>(),
                   zeros.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Muls(pageBuf, pageBuf, gap - 128, n);
            PipeBarrier<PIPE_V>();
            Add(mappedBuf, curDev, pageBuf, n);
            PipeBarrier<PIPE_V>();
            Adds(scratch, mappedBuf, -attentionCapacity, n);
            PipeBarrier<PIPE_V>();
            Cast(scratch.ReinterpretCast<float>(), scratch, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(vCapMask, scratch.ReinterpretCast<float>(), 0.0f, CMPMODE::LT, n);
            PipeBarrier<PIPE_V>();
            And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
                vCapMask.ReinterpretCast<uint16_t>(), maskHalf);
            PipeBarrier<PIPE_V>();
            uint64_t keptU64 = 0;
            GatherMask(outBuf, mappedBuf, vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, keptU64);
            PipeBarrier<PIPE_V>();
            return int32_t(keptU64);
        }
        Muls(pageBuf, pageBuf, gap - 128, n);
        PipeBarrier<PIPE_V>();
        Add(mappedBuf, curDev, pageBuf, n);
        PipeBarrier<PIPE_V>();
        Select(outBuf.ReinterpretCast<float>(), vMask, mappedBuf.ReinterpretCast<float>(),
               minusOne.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        uint64_t validU64 = 0;
        GatherMask(scratch, curDev, vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, validU64);
        PipeBarrier<PIPE_V>();
        return int32_t(validU64);
    }

    __aicore__ inline int32_t LookupInsert(int32_t host, __ubuf__ int32_t * __restrict__ keysPtr,
                                           __ubuf__ int16_t * __restrict__ valuesPtr, int32_t size)
    {
        int32_t h = HashSlot(host, size);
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
        int32_t h = HashSlot(host, size);
        for (int32_t probe = 0; probe < size; ++probe) {
            const int32_t key = keysPtr[h];
            if (key == -1) return -1;
            if (key == host) return h;
            if (++h == size) h = 0;
        }
        return -1;
    }

    __aicore__ inline int32_t Lookup(int32_t host) const
    {
        const int32_t size = hashSize;
        auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
        int32_t h = HashSlot(host, size);
        for (int32_t probe = 0; probe < size; ++probe) {
            int32_t key = keysPtr[h];
            if (key == -1) return -1;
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
        const int32_t hostRowsLim = int32_t(d.geometry[3]);
        const int32_t maxSrcPage = hostRowsLim > 0 ? int32_t((int64_t(hostRowsLim) + 127) / 128) : 0;
        TranslateBlock128TileVec(
            hostW, devW, srcPages, resPages, colByte, offset, lower, floats,
            vHostMask, vMask, vPageMask, hostRowsLim, maxSrcPage, int32_t(d.geometry[15]), n);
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
    __aicore__ inline bool SelectGroup(int32_t validRows)
    {
        const int32_t block = GetBlockIdx();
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
                const bool vecAttn = (gap >= 128 && gap <= (1 << 24)) &&
                                     (!compact || (attentionCapacity > 0 && attentionCapacity <= (1LL << 30))) &&
                                     (extraWords >= 2 * kTile + 16);
                if (vecAttn) {
                    auto zerosE = extra[0];
                    auto mappedE = extra[kTile];
                    auto vCapMaskE = extra[2 * kTile].ReinterpretCast<uint8_t>();
                    const int32_t maxValidPageE = compact
                        ? int32_t((attentionCapacity + int64_t(gap) - 1) / int64_t(gap))
                        : 0;
                    Sync<HardEvent::S_V>();
                    Duplicate(zerosE, int32_t(0), extent);
                    PipeBarrier<PIPE_V>();
                    const int32_t kept = MapAttentionTileVec(
                        result, devV, high, mappedE, scratch, zerosE, minusOne,
                        vMask, vCapMaskE, params, compact, gap, maxValidPageE, int32_t(attentionCapacity), extent);
                    Sync<HardEvent::V_S>();
                    Store(deviceOut, stageAt, devV, extent);
                    if (compact) {
                        Store(attentionOut, int64_t(row) * attentionStride + compactCount, result, kept);
                        compactCount += kept;
                    } else {
                        count += kept;
                        Store(attentionOut, int64_t(row) * attentionStride + base, result, extent);
                    }
                    Sync<HardEvent::S_MTE2>();
                    continue;
                }
                if (compact) {
                    auto *resPtr = reinterpret_cast<__ubuf__ int32_t *>(result.GetPhyAddr());
                    int32_t kept = 0;
                    const int64_t gap64 = int64_t(gap);
                    for (int32_t i = 0; i < extent; ++i) {
                        const int32_t device = devPtr[i];
                        if (device < 0) continue;
                        const int64_t mapped = int64_t(device >> 7) * gap64 + (device & 127);
                        if (mapped >= 0 && mapped < attentionCapacity) {
                            resPtr[kept++] = int32_t(mapped);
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

    __aicore__ inline int32_t LookupInsertOrderedReg(
        int32_t host, int32_t h,
        __ubuf__ int32_t * __restrict__ keysPtr,
        __ubuf__ int16_t * __restrict__ orderedPtr,
        int32_t hSize, int32_t &uReg) const
    {
        for (int32_t step = 0; step < hSize; ++step) {
            const int32_t cur = keysPtr[h];
            if (cur == host) return h;
            if (cur < 0) {
                keysPtr[h] = host;
                orderedPtr[uReg++] = int16_t(h);
                return h;
            }
            if (++h == hSize) h = 0;
        }
        return -1;
    }

    // 4x software-pipelined dense insert (outPtr ALREADY initialized with khsPtr[0..n) in PIPE_V!):
    // Hoists isPow2Hash outside the loop and inlines linear probe while issuing 4 independent
    // keysPtr[h0..h3] UB loads back-to-back to hide UB load-to-use latency.
    __aicore__ __attribute__((noinline)) void BatchInsertOrderedDenseInPlace(
        const __ubuf__ int32_t * __restrict__ khPtr,
        const __ubuf__ int32_t * __restrict__ khsPtr,
        __ubuf__ int32_t * __restrict__ outPtr,
        __ubuf__ int32_t * __restrict__ keysPtr,
        __ubuf__ int16_t * __restrict__ orderedPtr,
        int32_t n, int32_t hSize)
    {
        int32_t u = uniqueCold;
        int32_t err = error;
        const int32_t mask = int32_t(hashMask);
        int32_t i = 0;
        if (isPow2Hash) {
            auto probePow2 = [&](int32_t x, int32_t h) __aicore__ -> int32_t {
                for (int32_t step = 0; step < hSize; ++step) {
                    const int32_t cur = keysPtr[h];
                    if (cur == x) return h;
                    if (cur < 0) {
                        keysPtr[h] = x;
                        orderedPtr[u++] = int16_t(h);
                        return h;
                    }
                    h = (h + 1) & mask;
                }
                return -1;
            };
            for (; i + 3 < n; i += 4) {
                const int32_t x0 = khPtr[i],     x1 = khPtr[i + 1], x2 = khPtr[i + 2], x3 = khPtr[i + 3];
                const int32_t h0 = khsPtr[i],    h1 = khsPtr[i + 1], h2 = khsPtr[i + 2], h3 = khsPtr[i + 3];
                const int32_t k0 = keysPtr[h0],  k1 = keysPtr[h1],  k2 = keysPtr[h2],  k3 = keysPtr[h3];
                if ((k0 & k1 & k2 & k3) == -1 &&
                    h0 != h1 && h0 != h2 && h0 != h3 &&
                    h1 != h2 && h1 != h3 && h2 != h3) {
                    keysPtr[h0] = x0; keysPtr[h1] = x1; keysPtr[h2] = x2; keysPtr[h3] = x3;
                    orderedPtr[u] = int16_t(h0); orderedPtr[u + 1] = int16_t(h1);
                    orderedPtr[u + 2] = int16_t(h2); orderedPtr[u + 3] = int16_t(h3);
                    u += 4;
                    continue;
                }
                int32_t r0, r1, r2, r3;
                if (k0 < 0) { keysPtr[h0] = x0; orderedPtr[u++] = int16_t(h0); r0 = h0; }
                else if (k0 == x0) { r0 = h0; }
                else { r0 = probePow2(x0, (h0 + 1) & mask); outPtr[i] = r0; }

                if (h1 != r0) {
                    if (k1 < 0) { keysPtr[h1] = x1; orderedPtr[u++] = int16_t(h1); r1 = h1; }
                    else if (k1 == x1) { r1 = h1; }
                    else { r1 = probePow2(x1, (h1 + 1) & mask); outPtr[i + 1] = r1; }
                } else {
                    r1 = probePow2(x1, h1);
                    if (r1 != h1) outPtr[i + 1] = r1;
                }

                if (h2 != r0 && h2 != r1) {
                    if (k2 < 0) { keysPtr[h2] = x2; orderedPtr[u++] = int16_t(h2); r2 = h2; }
                    else if (k2 == x2) { r2 = h2; }
                    else { r2 = probePow2(x2, (h2 + 1) & mask); outPtr[i + 2] = r2; }
                } else {
                    r2 = probePow2(x2, h2);
                    if (r2 != h2) outPtr[i + 2] = r2;
                }

                if (h3 != r0 && h3 != r1 && h3 != r2) {
                    if (k3 < 0) { keysPtr[h3] = x3; orderedPtr[u++] = int16_t(h3); r3 = h3; }
                    else if (k3 == x3) { r3 = h3; }
                    else { r3 = probePow2(x3, (h3 + 1) & mask); outPtr[i + 3] = r3; }
                } else {
                    r3 = probePow2(x3, h3);
                    if (r3 != h3) outPtr[i + 3] = r3;
                }

                if ((r0 | r1 | r2 | r3) < 0) err = -1;
            }
            for (; i < n; ++i) {
                const int32_t h0 = khsPtr[i];
                const int32_t r0 = probePow2(khPtr[i], h0);
                if (r0 != h0) outPtr[i] = r0;
                if (r0 < 0) err = -1;
            }
        } else {
            for (; i < n; ++i) {
                const int32_t h0 = khsPtr[i];
                const int32_t r0 = LookupInsertOrderedReg(khPtr[i], h0, keysPtr, orderedPtr, hSize, u);
                if (r0 != h0) outPtr[i] = r0;
                if (r0 < 0) err = -1;
            }
        }
        uniqueCold = u;
        error = err;
    }

    // 4x software-pipelined sparse insert (writes outPtr[kpPtr[i]] = h) with hoisted isPow2Hash.
    __aicore__ __attribute__((noinline)) void BatchInsertOrderedSparse(
        const __ubuf__ int32_t * __restrict__ khPtr,
        const __ubuf__ int32_t * __restrict__ kpPtr,
        const __ubuf__ int32_t * __restrict__ khsPtr,
        __ubuf__ int32_t * __restrict__ outPtr,
        __ubuf__ int32_t * __restrict__ keysPtr,
        __ubuf__ int16_t * __restrict__ orderedPtr,
        int32_t n, int32_t hSize)
    {
        int32_t u = uniqueCold;
        int32_t err = error;
        const int32_t mask = int32_t(hashMask);
        int32_t i = 0;
        if (isPow2Hash) {
            auto probePow2 = [&](int32_t x, int32_t h) __aicore__ -> int32_t {
                for (int32_t step = 0; step < hSize; ++step) {
                    const int32_t cur = keysPtr[h];
                    if (cur == x) return h;
                    if (cur < 0) {
                        keysPtr[h] = x;
                        orderedPtr[u++] = int16_t(h);
                        return h;
                    }
                    h = (h + 1) & mask;
                }
                return -1;
            };
            for (; i + 3 < n; i += 4) {
                const int32_t x0 = khPtr[i],     x1 = khPtr[i + 1], x2 = khPtr[i + 2], x3 = khPtr[i + 3];
                const int32_t h0 = khsPtr[i],    h1 = khsPtr[i + 1], h2 = khsPtr[i + 2], h3 = khsPtr[i + 3];
                const int32_t k0 = keysPtr[h0],  k1 = keysPtr[h1],  k2 = keysPtr[h2],  k3 = keysPtr[h3];
                if ((k0 & k1 & k2 & k3) == -1 &&
                    h0 != h1 && h0 != h2 && h0 != h3 &&
                    h1 != h2 && h1 != h3 && h2 != h3) {
                    keysPtr[h0] = x0; keysPtr[h1] = x1; keysPtr[h2] = x2; keysPtr[h3] = x3;
                    orderedPtr[u] = int16_t(h0); orderedPtr[u + 1] = int16_t(h1);
                    orderedPtr[u + 2] = int16_t(h2); orderedPtr[u + 3] = int16_t(h3);
                    outPtr[kpPtr[i]] = h0; outPtr[kpPtr[i + 1]] = h1;
                    outPtr[kpPtr[i + 2]] = h2; outPtr[kpPtr[i + 3]] = h3;
                    u += 4;
                    continue;
                }
                int32_t r0, r1, r2, r3;
                if (k0 < 0) { keysPtr[h0] = x0; orderedPtr[u++] = int16_t(h0); r0 = h0; }
                else if (k0 == x0) { r0 = h0; }
                else { r0 = probePow2(x0, (h0 + 1) & mask); }

                if (h1 != r0) {
                    if (k1 < 0) { keysPtr[h1] = x1; orderedPtr[u++] = int16_t(h1); r1 = h1; }
                    else if (k1 == x1) { r1 = h1; }
                    else { r1 = probePow2(x1, (h1 + 1) & mask); }
                } else {
                    r1 = probePow2(x1, h1);
                }

                if (h2 != r0 && h2 != r1) {
                    if (k2 < 0) { keysPtr[h2] = x2; orderedPtr[u++] = int16_t(h2); r2 = h2; }
                    else if (k2 == x2) { r2 = h2; }
                    else { r2 = probePow2(x2, (h2 + 1) & mask); }
                } else {
                    r2 = probePow2(x2, h2);
                }

                if (h3 != r0 && h3 != r1 && h3 != r2) {
                    if (k3 < 0) { keysPtr[h3] = x3; orderedPtr[u++] = int16_t(h3); r3 = h3; }
                    else if (k3 == x3) { r3 = h3; }
                    else { r3 = probePow2(x3, (h3 + 1) & mask); }
                } else {
                    r3 = probePow2(x3, h3);
                }

                outPtr[kpPtr[i]] = r0; outPtr[kpPtr[i + 1]] = r1;
                outPtr[kpPtr[i + 2]] = r2; outPtr[kpPtr[i + 3]] = r3;
                if ((r0 | r1 | r2 | r3) < 0) err = -1;
            }
            for (; i < n; ++i) {
                const int32_t r0 = probePow2(khPtr[i], khsPtr[i]);
                if (r0 < 0) err = -1;
                outPtr[kpPtr[i]] = r0;
            }
        } else {
            for (; i < n; ++i) {
                const int32_t r0 = LookupInsertOrderedReg(khPtr[i], khsPtr[i], keysPtr, orderedPtr, hSize, u);
                if (r0 < 0) err = -1;
                outPtr[kpPtr[i]] = r0;
            }
        }
        uniqueCold = u;
        error = err;
    }

    // Emit rows [rowStart..end) strided by rowStep using pre-resolved values[]
    // (where hits hold slot >= 0 and misses hold -(rank + 2)) and evictSlots16.
    // Zero scalar miss loop: 100% PIPE_V for both 0% and 100% miss rates.
    __aicore__ __attribute__((noinline)) void CoopEmitRows(
        int32_t rowStart, int32_t rowStep,
        int32_t groupFirst, int32_t groupEnd,
        int32_t groupRefs, int32_t groupMisses,
        bool allResidentFast,
        LocalTensor<int16_t> &evictSlots16)
    {
        const bool compact = d.geometry[23] != 0;
        const int64_t attentionCapacity = d.geometry[23];
        const int32_t gap = int32_t(d.geometry[19]);
        const int64_t attentionStride = d.geometry[18];
        const int32_t maxValidPage = compact
            ? int32_t((attentionCapacity + int64_t(gap) - 1) / int64_t(gap))
            : 0;
        constexpr int32_t eTile = 512;

        // keys[] has >= 8192 ints (16384 for typical shapes) and is completely free during CoopEmitRows.
        LocalTensor<int32_t> stageBufs[2] = {keys[0], keys[eTile]};
        LocalTensor<int32_t> devBufs[2] = {keys[2 * eTile], keys[3 * eTile]};
        LocalTensor<int32_t> resBufs[2] = {keys[4 * eTile], keys[5 * eTile]};
        auto scratch5 = keys[6 * eTile];
        auto coldPos5 = keys[7 * eTile];
        auto coldHost5 = keys[8 * eTile];
        auto minusTwo5 = keys[9 * eTile];
        auto zeros5 = keys[10 * eTile];
        auto minusOne5 = keys[11 * eTile];
        auto blkTile = keys[12 * eTile];   // hot/128 <= 256 ints
        auto vMask5 = keys[13 * eTile].ReinterpretCast<uint8_t>();
        auto vMissMask5 = keys[13 * eTile + 16].ReinterpretCast<uint8_t>();
        auto vCapMask5 = keys[13 * eTile + 32].ReinterpretCast<uint8_t>();

        if (!allResidentFast) {
            PreloadHotBlocks(blkTile);
        }
        Duplicate(zeros5, int32_t(0), eTile);
        Duplicate(minusOne5, int32_t(-1), eTile);
        Duplicate(minusTwo5, int32_t(-2), eTile);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();

        GlobalTensor<int32_t> stageG, devInG, devOutG, attnOutG, vcG, scG, errG;
        stageG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
        devInG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[9]));
        devOutG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
        attnOutG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[9]));
        if (d.pointers[11]) vcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[11]));
        scG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[14]));
        errG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[17]));

        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        // The last tile of a row may be partial (topk need not be a multiple of eTile). Its lanes at or
        // past topk are filled with -1 so they behave exactly like an invalid token, and only the real
        // lanes are written back (the row-major outputs have no room for padding columns).
        const int32_t tilesPerRow = (topk + eTile - 1) / eTile;
        static constexpr event_t kInEv[2] = {EVENT_ID0, EVENT_ID1};
        static constexpr event_t kOutEv[2] = {EVENT_ID2, EVENT_ID3};

        for (int32_t row = rowStart; row < groupEnd; row += rowStep) {
            bool outBusy[2] = {false, false};
            int32_t compactCount = 0;

            if (!allResidentFast) {
                DataCopyPad(stageBufs[0], stageG[int64_t(row) * topk],
                            DataCopyExtParams{1, uint32_t(eTile * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            DataCopyPad(devBufs[0], devInG[int64_t(row) * attentionStride],
                        DataCopyExtParams{1, uint32_t(eTile * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kInEv[0]);

            for (int32_t ti = 0; ti < tilesPerRow; ++ti) {
                const int32_t cur = ti & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t base = ti * eTile;

                if (ti + 1 < tilesPerRow) {
                    if (ti >= 1) WaitFlag<HardEvent::MTE3_MTE2>(kOutEv[nxt]);
                    const int32_t nb = (ti + 1) * eTile;
                    const int32_t nn = topk - nb < eTile ? topk - nb : eTile;
                    if (nn < eTile) {
                        Sync<HardEvent::MTE3_V>();
                        if (!allResidentFast) Duplicate(stageBufs[nxt], int32_t(-1), eTile);
                        Duplicate(devBufs[nxt], int32_t(-1), eTile);
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_MTE2>();
                    }
                    if (!allResidentFast) {
                        DataCopyPad(stageBufs[nxt], stageG[int64_t(row) * topk + nb],
                                    DataCopyExtParams{1, uint32_t(nn * sizeof(int32_t)), 0, 0, 0},
                                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    }
                    DataCopyPad(devBufs[nxt], devInG[int64_t(row) * attentionStride + nb],
                                DataCopyExtParams{1, uint32_t(nn * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kInEv[nxt]);
                }

                WaitFlag<HardEvent::MTE2_V>(kInEv[cur]);
                auto curDev = devBufs[cur];
                if (!allResidentFast) {
                    auto curStage = stageBufs[cur];
                    Cast(scratch5.ReinterpretCast<float>(), curStage, RoundMode::CAST_NONE, eTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(vMask5, scratch5.ReinterpretCast<float>(), 0.0f, CMPMODE::GE, eTile);
                    Max(coldPos5, curStage, zeros5, eTile);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(coldPos5.ReinterpretCast<uint32_t>(), coldPos5.ReinterpretCast<uint32_t>(),
                              uint32_t(1), eTile);
                    PipeBarrier<PIPE_V>();
                    Gather(coldHost5.ReinterpretCast<uint16_t>(), values.ReinterpretCast<uint16_t>(),
                           coldPos5.ReinterpretCast<uint32_t>(), 0, uint32_t(eTile));
                    PipeBarrier<PIPE_V>();
                    Cast(scratch5.ReinterpretCast<float>(), coldHost5.ReinterpretCast<int16_t>(),
                         RoundMode::CAST_NONE, eTile);
                    PipeBarrier<PIPE_V>();
                    Cast(coldPos5, scratch5.ReinterpretCast<float>(), RoundMode::CAST_RINT, eTile);
                    PipeBarrier<PIPE_V>();
                    if (groupMisses > 0) {
                        CompareScalar(vMissMask5, scratch5.ReinterpretCast<float>(), 0.0f, CMPMODE::LT, eTile);
                        Sub(coldHost5, minusTwo5, coldPos5, eTile);
                        PipeBarrier<PIPE_V>();
                        Max(coldHost5, coldHost5, zeros5, eTile);
                        PipeBarrier<PIPE_V>();
                        ShiftLeft(coldHost5.ReinterpretCast<uint32_t>(), coldHost5.ReinterpretCast<uint32_t>(),
                                  uint32_t(1), eTile);
                        PipeBarrier<PIPE_V>();
                        Gather(scratch5.ReinterpretCast<uint16_t>(), evictSlots16.ReinterpretCast<uint16_t>(),
                               coldHost5.ReinterpretCast<uint32_t>(), 0, uint32_t(eTile));
                        PipeBarrier<PIPE_V>();
                        Cast(coldHost5.ReinterpretCast<float>(), scratch5.ReinterpretCast<int16_t>(),
                             RoundMode::CAST_NONE, eTile);
                        PipeBarrier<PIPE_V>();
                        Cast(scratch5, coldHost5.ReinterpretCast<float>(), RoundMode::CAST_RINT, eTile);
                        PipeBarrier<PIPE_V>();
                        Select(coldPos5.ReinterpretCast<float>(), vMissMask5, scratch5.ReinterpretCast<float>(),
                               coldPos5.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, eTile);
                        PipeBarrier<PIPE_V>();
                    }
                    Max(coldPos5, coldPos5, zeros5, eTile);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(coldHost5.ReinterpretCast<uint32_t>(), coldPos5.ReinterpretCast<uint32_t>(),
                               uint32_t(7), eTile);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(scratch5.ReinterpretCast<uint32_t>(), coldHost5.ReinterpretCast<uint32_t>(),
                              uint32_t(7), eTile);
                    PipeBarrier<PIPE_V>();
                    Sub(coldPos5, coldPos5, scratch5, eTile);
                    ShiftLeft(coldHost5.ReinterpretCast<uint32_t>(), coldHost5.ReinterpretCast<uint32_t>(),
                              uint32_t(2), eTile);
                    PipeBarrier<PIPE_V>();
                    Gather(scratch5, blkTile, coldHost5.ReinterpretCast<uint32_t>(), 0, uint32_t(eTile));
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(scratch5.ReinterpretCast<uint32_t>(), scratch5.ReinterpretCast<uint32_t>(),
                              uint32_t(7), eTile);
                    PipeBarrier<PIPE_V>();
                    Add(scratch5, scratch5, coldPos5, eTile);
                    PipeBarrier<PIPE_V>();
                    Select(curDev.ReinterpretCast<float>(), vMask5, scratch5.ReinterpretCast<float>(),
                           curDev.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, eTile);
                    PipeBarrier<PIPE_V>();
                }

                if (outBusy[cur]) {
                    WaitFlag<HardEvent::MTE3_V>(kOutEv[cur]);
                }
                const int32_t kept = MapAttentionTileVec(
                    resBufs[cur], curDev, coldPos5, coldHost5, scratch5, zeros5, minusOne5,
                    vMask5, vCapMask5, params, compact, gap, maxValidPage, int32_t(attentionCapacity), eTile);
                const int32_t tn = topk - base < eTile ? topk - base : eTile;
                Sync<HardEvent::V_MTE3>();
                DataCopyPad(devOutG[int64_t(row) * topk + base], curDev,
                            DataCopyExtParams{1, uint32_t(tn * sizeof(int32_t)), 0, 0, 0});
                if (compact) {
                    if (kept > 0) {
                        DataCopyPad(attnOutG[int64_t(row) * attentionStride + compactCount], resBufs[cur],
                                    DataCopyExtParams{1, uint32_t(kept * sizeof(int32_t)), 0, 0, 0});
                    }
                } else {
                    DataCopyPad(attnOutG[int64_t(row) * attentionStride + base], resBufs[cur],
                                DataCopyExtParams{1, uint32_t(tn * sizeof(int32_t)), 0, 0, 0});
                }
                compactCount += kept;
                if (ti + 1 == tilesPerRow && compact && compactCount < topk) {
                    for (int32_t fb = compactCount; fb < topk; fb += eTile) {
                        const int32_t fext = topk - fb < eTile ? topk - fb : eTile;
                        DataCopyPad(attnOutG[int64_t(row) * attentionStride + fb], minusOne5,
                                    DataCopyExtParams{1, uint32_t(fext * sizeof(int32_t)), 0, 0, 0});
                    }
                }
                SetFlag<HardEvent::MTE3_V>(kOutEv[cur]);
                if (ti + 2 < tilesPerRow) SetFlag<HardEvent::MTE3_MTE2>(kOutEv[cur]);
                outBusy[cur] = true;
            }
            if (outBusy[0]) WaitFlag<HardEvent::MTE3_V>(kOutEv[0]);
            if (outBusy[1]) WaitFlag<HardEvent::MTE3_V>(kOutEv[1]);
            Sync<HardEvent::V_S>();
            // Write per-row counts, swap_counts, errors
            auto rowOut = io[0];
            rowOut.SetValue(0, compactCount);
            int32_t sw = groupMisses - (row - groupFirst) * topk;
            sw = sw < 0 ? 0 : (sw > topk ? topk : sw);
            rowOut.SetValue(8, sw);
            for (int32_t j = 0; j < 8; ++j) rowOut.SetValue(16 + j, 0);
            if (row == groupFirst) {
                rowOut.SetValue(16 + 0, 0);
                rowOut.SetValue(16 + 1, groupRefs - groupMisses);
                rowOut.SetValue(16 + 2, groupMisses);
            }
            Sync<HardEvent::S_MTE3>();
            if (d.pointers[11]) {
                DataCopyPad(vcG[int64_t(row) * d.geometry[20]], rowOut[0],
                            DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            }
            DataCopyPad(scG[row], rowOut[8],
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            DataCopyPad(errG[int64_t(row) * 8], rowOut[16],
                        DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
            Sync<HardEvent::S_MTE2>();
        }
    }

    __aicore__ inline void WriteAlignedU16(
        GlobalTensor<int16_t> &dstG, int64_t dstOff,
        LocalTensor<int16_t> &srcBuf, int32_t srcOff, int32_t len)
    {
        if (len <= 0) return;
        const int32_t misalign = srcOff & 15;
        if (misalign == 0) {
            DataCopyPad(dstG[dstOff], srcBuf[srcOff],
                        DataCopyExtParams{1, uint32_t(len * sizeof(int16_t)), 0, 0, 0});
        } else {
            const int32_t head = (16 - misalign) < len ? (16 - misalign) : len;
            auto hBuf = io[256].ReinterpretCast<int16_t>();
            auto *hp = reinterpret_cast<__ubuf__ int16_t *>(hBuf.GetPhyAddr());
            auto *ep = reinterpret_cast<const __ubuf__ int16_t *>(srcBuf.GetPhyAddr()) + srcOff;
            for (int32_t j = 0; j < head; ++j) hp[j] = ep[j];
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(dstG[dstOff], hBuf,
                        DataCopyExtParams{1, uint32_t(head * sizeof(int16_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
            if (len > head) {
                DataCopyPad(dstG[dstOff + head], srcBuf[srcOff + head],
                            DataCopyExtParams{1, uint32_t((len - head) * sizeof(int16_t)), 0, 0, 0});
            }
        }
    }

    static constexpr int32_t kMaxPartitionWorkers = 7;
    static constexpr int32_t kMaxTagWorkers = 14;
    static constexpr int32_t kSuffixOffset = kMaxTagWorkers * 16;  // int32 words after tag summaries
    static_assert(kSuffixOffset + kBoundaryStride / 2 <= 256, "suffix block overlaps unaligned DMA scratch");

    struct VictimRun {
        int32_t offset;
        int32_t count;
    };

    __aicore__ __attribute__((noinline)) void CoopLoadEvictSlices(
        LocalTensor<int16_t> &evDst,
        GlobalTensor<int16_t> &wsP3EvictG,
        const VictimRun *runs, int32_t numRuns)
    {
        if (misses <= 0) return;
        if (misses <= runs[0].count) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(evDst, wsP3EvictG[runs[0].offset],
                        DataCopyExtParams{1, uint32_t(misses * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            return;
        }
        auto *dstPtr = reinterpret_cast<__ubuf__ int16_t *>(evDst.GetPhyAddr());
        auto stg16 = io[256].ReinterpretCast<int16_t>();
        int32_t collected = 0;
        for (int32_t w = 0; w < numRuns && collected < misses; ++w) {
            const int32_t eW = runs[w].count;
            if (eW <= 0) continue;
            const int32_t take = (misses - collected) < eW ? (misses - collected) : eW;
            const int64_t wsSliceBase = runs[w].offset;
            for (int32_t off = 0; off < take; off += 512) {
                const int32_t n = take - off < 512 ? take - off : 512;
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(stg16, wsP3EvictG[wsSliceBase + off],
                            DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                CopyInt16Fast(dstPtr + collected,
                              reinterpret_cast<const __ubuf__ int16_t *>(stg16.GetPhyAddr()), n);
                collected += n;
            }
        }
    }

    // Shared 512-wide double-buffered page-table translation over tile range [tStart..tEnd).
    // Writes resolved (hostG), attention (devG), and physical staging (stageG = cold ? host : -1).
    // Used by both ProcessCooperative (Step 1A) and ProcessSingleGroupVec (Phase 1A).
    __aicore__ __attribute__((noinline)) int32_t TranslateTiles512Vec(
        int32_t tStart, int32_t tEnd, int32_t p1Cols)
    {
        if (tStart >= tEnd) return 0;
        constexpr int32_t p1Tile = 512;
        constexpr int32_t p1MaskHalf = p1Tile / 16;
        constexpr int32_t p1MaskWords = p1MaskHalf / 2;
        // Rows may end with a partial tile (topk need not be a multiple of p1Tile).
        const int32_t tilesPerRow = (topk + p1Tile - 1) / p1Tile;
        const int32_t tailElems = topk % p1Tile;
        const int32_t myTiles = tEnd - tStart;
        const int32_t topkV = topk;
        // Number of real (non-padding) lanes in the tile that starts at column `tileBase` of a row.
        auto TileLen = [topkV](int32_t tileBase) __aicore__ -> int32_t {
            const int32_t remaining = topkV - tileBase;
            return remaining < p1Tile ? remaining : p1Tile;
        };

        auto srcPages = values.ReinterpretCast<int32_t>();
        auto resPages = keys[0];
        auto vHostMask = extra[0 * p1MaskWords].ReinterpretCast<uint8_t>();
        auto vValidH = extra[1 * p1MaskWords].ReinterpretCast<uint8_t>();
        auto vValidD = extra[2 * p1MaskWords].ReinterpretCast<uint8_t>();
        auto vCold = extra[3 * p1MaskWords].ReinterpretCast<uint8_t>();
        auto vTmpM = extra[6 * p1MaskWords].ReinterpretCast<uint8_t>();
        auto vTail = extra[7 * p1MaskWords].ReinterpretCast<uint8_t>();

        LocalTensor<int32_t> tokenBufs[2] = {order[0 * p1Tile], order[1 * p1Tile]};
        LocalTensor<int32_t> hostBufs[2] = {order[2 * p1Tile], order[3 * p1Tile]};
        LocalTensor<int32_t> devBufs[2] = {order[4 * p1Tile], order[5 * p1Tile]};
        LocalTensor<int32_t> stageBufs[2] = {order[6 * p1Tile], order[7 * p1Tile]};
        auto lower5 = order[8 * p1Tile];
        auto upper5 = order[9 * p1Tile];
        auto zeros5 = order[10 * p1Tile];
        auto w0 = order[11 * p1Tile];
        auto w1 = order[12 * p1Tile];
        auto w2 = order[13 * p1Tile];
        auto w5 = order[14 * p1Tile];
        auto floats = order[15 * p1Tile].ReinterpretCast<float>();

        Duplicate(lower5, int32_t(-1), p1Tile);
        Duplicate(upper5, p1Cols * 128 - 1, p1Tile);
        Duplicate(zeros5, int32_t(0), p1Tile);
        if (tailElems != 0) {
            // vTail[i] = (i < tailElems): the padding lanes of a partial tile are replaced by -1 (no token).
            CreateVecIndex(w5, int32_t(0), uint32_t(p1Tile));
            Cast(floats, w5, RoundMode::CAST_NONE, p1Tile);
            PipeBarrier<PIPE_V>();
            CompareScalar(vTail, floats, static_cast<float>(tailElems), CMPMODE::LT, p1Tile);
        }
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();

        GlobalTensor<int32_t> logicalG, srcPageG, resPageG, hostG, devG, stageG;
        logicalG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
        srcPageG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[3]));
        resPageG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
        stageG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
        devG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[9]));
        hostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[10]));

        const int64_t logicalStride = d.geometry[4];
        const int64_t devStride = d.geometry[18];
        const int32_t hostRowsLim = int32_t(d.geometry[3]);
        const int32_t maxSrcPage = hostRowsLim > 0 ? int32_t((int64_t(hostRowsLim) + 127) / 128) : 0;
        const int32_t nullBlock = int32_t(d.geometry[15]);

        DataCopyPad(srcPages, srcPageG[int64_t(request) * d.geometry[9]],
                    DataCopyExtParams{1, uint32_t(p1Cols * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(resPages, resPageG[int64_t(state) * d.geometry[13]],
                    DataCopyExtParams{1, uint32_t(p1Cols * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();

        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        static constexpr event_t kInEv[2] = {EVENT_ID0, EVENT_ID1};
        static constexpr event_t kOutEv[2] = {EVENT_ID2, EVENT_ID3};
        bool outBusy[2] = {false, false};
        int32_t coldCnt = 0;

        const int32_t r0 = first + tStart / tilesPerRow;
        const int32_t b0 = (tStart % tilesPerRow) * p1Tile;
        DataCopyPad(tokenBufs[0], logicalG[int64_t(r0) * logicalStride + b0],
                    DataCopyExtParams{1, uint32_t(TileLen(b0) * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(kInEv[0]);

        for (int32_t ti = 0; ti < myTiles; ++ti) {
            const int32_t cur = ti & 1;
            const int32_t nxt = cur ^ 1;
            const int32_t gTile = tStart + ti;
            const int32_t row = first + gTile / tilesPerRow;
            const int32_t base = (gTile % tilesPerRow) * p1Tile;

            if (ti + 1 < myTiles) {
                if (ti >= 1) WaitFlag<HardEvent::V_MTE2>(kInEv[nxt]);
                const int32_t nTile = gTile + 1;
                const int32_t nRow = first + nTile / tilesPerRow;
                const int32_t nBase = (nTile % tilesPerRow) * p1Tile;
                DataCopyPad(tokenBufs[nxt], logicalG[int64_t(nRow) * logicalStride + nBase],
                            DataCopyExtParams{1, uint32_t(TileLen(nBase) * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(kInEv[nxt]);
            }
            WaitFlag<HardEvent::MTE2_V>(kInEv[cur]);
            auto curTok = tokenBufs[cur];
            auto curHost = hostBufs[cur];
            auto curDev = devBufs[cur];
            auto curStage = stageBufs[cur];
            const int32_t n = TileLen(base);
            auto tok = curTok;

            if (n < p1Tile) {
                // Padding lanes hold stale data from the previous tile: turn them into "no token" (-1).
                Select(w5.ReinterpretCast<float>(), vTail, curTok.ReinterpretCast<float>(),
                       lower5.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, p1Tile);
                PipeBarrier<PIPE_V>();
                tok = w5;
            }

            Max(w0, tok, zeros5, p1Tile);
            Min(w1, tok, upper5, p1Tile);
            PipeBarrier<PIPE_V>();
            Sub(w2, tok, w0, p1Tile);
            Sub(w1, tok, w1, p1Tile);
            PipeBarrier<PIPE_V>();
            Or(w2.ReinterpretCast<uint16_t>(), w2.ReinterpretCast<uint16_t>(),
               w1.ReinterpretCast<uint16_t>(), p1Tile * 2);
            PipeBarrier<PIPE_V>();
            Cast(floats, w2, RoundMode::CAST_NONE, p1Tile);
            Min(w0, w0, upper5, p1Tile);
            PipeBarrier<PIPE_V>();
            CompareScalar(vHostMask, floats, 0.0f, CMPMODE::EQ, p1Tile);
            ShiftRight(w1.ReinterpretCast<uint32_t>(), w0.ReinterpretCast<uint32_t>(), uint32_t(7), p1Tile);
            PipeBarrier<PIPE_V>();
            ShiftLeft(w2.ReinterpretCast<uint32_t>(), w1.ReinterpretCast<uint32_t>(), uint32_t(7), p1Tile);
            PipeBarrier<PIPE_V>();
            Sub(w2, w0, w2, p1Tile);
            ShiftLeft(w1.ReinterpretCast<uint32_t>(), w1.ReinterpretCast<uint32_t>(), uint32_t(2), p1Tile);
            PipeBarrier<PIPE_V>();
            if (ti + 2 < myTiles) SetFlag<HardEvent::V_MTE2>(kInEv[cur]);

            if (outBusy[cur]) {
                WaitFlag<HardEvent::MTE3_V>(kOutEv[cur]);
                outBusy[cur] = false;
            }
            TranslateBlock128TileVec(
                curHost, curDev, srcPages, resPages, w1, w2, lower5, floats,
                vHostMask, vValidH, vTmpM, hostRowsLim, maxSrcPage, nullBlock, p1Tile);
            Cast(floats, curHost, RoundMode::CAST_NONE, p1Tile);
            PipeBarrier<PIPE_V>();
            CompareScalar(vValidH, floats, 0.0f, CMPMODE::GE, p1Tile);
            Cast(floats, curDev, RoundMode::CAST_NONE, p1Tile);
            PipeBarrier<PIPE_V>();
            CompareScalar(vValidD, floats, 0.0f, CMPMODE::GE, p1Tile);
            PipeBarrier<PIPE_V>();
            Not(vCold.ReinterpretCast<uint16_t>(), vValidD.ReinterpretCast<uint16_t>(), p1MaskHalf);
            PipeBarrier<PIPE_V>();
            And(vCold.ReinterpretCast<uint16_t>(), vCold.ReinterpretCast<uint16_t>(),
                vValidH.ReinterpretCast<uint16_t>(), p1MaskHalf);
            PipeBarrier<PIPE_V>();
            Select(curStage.ReinterpretCast<float>(), vCold, curHost.ReinterpretCast<float>(),
                   lower5.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, p1Tile);
            uint64_t coldU64 = 0;
            GatherMask(w5, curHost, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(p1Tile), params, coldU64);
            PipeBarrier<PIPE_V>();
            coldCnt += int32_t(coldU64);

            Sync<HardEvent::V_MTE3>();
            const int64_t rowOff = int64_t(row) * topk + base;
            const uint32_t outBytes = uint32_t(n * sizeof(int32_t));
            DataCopyPad(hostG[rowOff], curHost, DataCopyExtParams{1, outBytes, 0, 0, 0});
            DataCopyPad(devG[int64_t(row) * devStride + base], curDev, DataCopyExtParams{1, outBytes, 0, 0, 0});
            DataCopyPad(stageG[rowOff], curStage, DataCopyExtParams{1, outBytes, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(kOutEv[cur]);
            outBusy[cur] = true;
        }
        if (outBusy[0]) WaitFlag<HardEvent::MTE3_V>(kOutEv[0]);
        if (outBusy[1]) WaitFlag<HardEvent::MTE3_V>(kOutEv[1]);
        Sync<HardEvent::V_S>();
        return coldCnt;
    }

    // Shared 1024/512-wide double-buffered cold-token union into keys[] + ordered hash indices in values[].
    // Overwrites stageG[first*topk .. end*topk) in-place with resolved hash slots (or -1).
    // Used by both ProcessCooperative (Step 1B) and ProcessSingleGroupVec (Phase 1B).
    __aicore__ __attribute__((noinline)) void BuildColdHashTableVec()
    {
        // The cooperative path admits every top-k that is a multiple of 8 (>= 512), not only multiples of
        // 1024, so use1024 is false and the 512-wide chunk must handle a partial last chunk.
        const bool use1024 = resolver_coop_topk(topk) && (topk % 1024 == 0) && (orderWords >= 9 * 1024) &&
            (extraWords >= 8 * 1024 + 256);
        const int32_t chunk = use1024 ? 1024 : 512;
        const int32_t maskHalf = chunk / 16;
        const int32_t maskWords = maskHalf / 2;
        const int64_t totalElems = (int64_t(end) - first) * topk;
        const int32_t numChunks = int32_t((totalElems + chunk - 1) / chunk);
        const int32_t lastElems = int32_t(totalElems - int64_t(numChunks - 1) * chunk);
        const int32_t row0Chunks = topk / chunk;
        const int64_t grpBase = int64_t(first) * topk;
        const int32_t hSize = hashSize;

        LocalTensor<int32_t> inBufs[2] = {order[0 * chunk], order[1 * chunk]};
        LocalTensor<int32_t> outBufs[2] = {order[2 * chunk], order[3 * chunk]};
        auto tSafe = order[4 * chunk];
        auto tA = order[5 * chunk];
        auto tB = order[6 * chunk];
        auto tH0 = order[7 * chunk];
        auto tK0 = order[8 * chunk];

        auto tH1 = extra[0 * chunk];
        auto tTmp1 = extra[1 * chunk];
        auto tTmp2 = extra[2 * chunk];
        auto floats = extra[3 * chunk].ReinterpretCast<float>();
        auto fSafe = extra[4 * chunk].ReinterpretCast<float>();
        auto idxChunk = extra[5 * chunk];
        auto zeros = extra[6 * chunk];
        auto lower = extra[7 * chunk];
        const int32_t mOff = 8 * chunk;
        auto vCold = extra[mOff + 0 * maskWords].ReinterpretCast<uint8_t>();
        auto vHit0 = extra[mOff + 1 * maskWords].ReinterpretCast<uint8_t>();
        auto vMiss0 = extra[mOff + 2 * maskWords].ReinterpretCast<uint8_t>();
        auto vTmpM = extra[mOff + 3 * maskWords].ReinterpretCast<uint8_t>();

        CreateVecIndex(idxChunk, int32_t(0), uint32_t(chunk));
        Duplicate(zeros, int32_t(0), chunk);
        Duplicate(lower, int32_t(-1), chunk);
        Duplicate(keys, int32_t(-1), hSize);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();

        GlobalTensor<int32_t> stageG;
        stageG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
        auto *orderedPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
        static constexpr event_t kInEv[2] = {EVENT_ID0, EVENT_ID1};
        static constexpr event_t kOutEv[2] = {EVENT_ID2, EVENT_ID3};
        bool outBusy[2] = {false, false};

        // The group range [first * topk, end * topk) is walked in flat chunks, so the last chunk can be
        // partial when topk is not a multiple of `chunk`. Its padding lanes are set to -1 (not a cold token).
        const int32_t firstElems = numChunks == 1 ? lastElems : chunk;
        if (firstElems < chunk) {
            Duplicate(inBufs[0], int32_t(-1), chunk);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_MTE2>();
        }
        DataCopyPad(inBufs[0], stageG[grpBase],
                    DataCopyExtParams{1, uint32_t(firstElems * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(kInEv[0]);

        bool skipProbeDense = false;
        for (int32_t c = 0; c < numChunks; ++c) {
            const int32_t cur = c & 1;
            const int32_t nxt = cur ^ 1;
            const int64_t cOff = grpBase + int64_t(c) * chunk;
            if (c + 1 < numChunks) {
                if (c >= 1) WaitFlag<HardEvent::V_MTE2>(kInEv[nxt]);
                const int32_t nextElems = c + 2 == numChunks ? lastElems : chunk;
                if (nextElems < chunk) {
                    Sync<HardEvent::V_MTE2>();
                    Duplicate(inBufs[nxt], int32_t(-1), chunk);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_MTE2>();
                }
                DataCopyPad(inBufs[nxt], stageG[cOff + chunk],
                            DataCopyExtParams{1, uint32_t(nextElems * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(kInEv[nxt]);
            }
            WaitFlag<HardEvent::MTE2_V>(kInEv[cur]);
            auto curIn = inBufs[cur];
            auto curOut = outBufs[cur];
            Cast(floats, curIn, RoundMode::CAST_NONE, chunk);
            Max(tSafe, curIn, zeros, chunk);
            PipeBarrier<PIPE_V>();
            if (c + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(kInEv[cur]);
            CompareScalar(vCold, floats, 0.0f, CMPMODE::GE, chunk);
            if (outBusy[cur]) {
                WaitFlag<HardEvent::MTE3_V>(kOutEv[cur]);
                outBusy[cur] = false;
            }
            if (c < row0Chunks || skipProbeDense) {
                ComputeHashVec(curOut, tSafe, tA, tB, chunk);
                uint64_t coldCnt = 0;
                GatherMask(tTmp2, tSafe, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(chunk), params, coldCnt);
                PipeBarrier<PIPE_V>();
                if (coldCnt == uint64_t(chunk)) {
                    Sync<HardEvent::V_S>();
                    auto *khPtr = reinterpret_cast<const __ubuf__ int32_t *>(tSafe.GetPhyAddr());
                    auto *outPtr = reinterpret_cast<__ubuf__ int32_t *>(curOut.GetPhyAddr());
                    const int32_t prevU = uniqueCold;
                    BatchInsertOrderedDenseInPlace(khPtr, outPtr, outPtr, keysPtr, orderedPtr, chunk, hSize);
                    if (c >= row0Chunks && (uniqueCold - prevU) < (chunk * 3 / 4)) {
                        skipProbeDense = false;
                    }
                    Sync<HardEvent::S_V>();
                } else if (coldCnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tA, idxChunk, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(chunk), params, posCnt);
                    GatherMask(tB, curOut, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(chunk), params, posCnt);
                    PipeBarrier<PIPE_V>();
                    Duplicate(curOut, int32_t(-1), chunk);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto *khPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp2.GetPhyAddr());
                    auto *kpPtr = reinterpret_cast<const __ubuf__ int32_t *>(tA.GetPhyAddr());
                    auto *khsPtr = reinterpret_cast<const __ubuf__ int32_t *>(tB.GetPhyAddr());
                    auto *outPtr = reinterpret_cast<__ubuf__ int32_t *>(curOut.GetPhyAddr());
                    const int32_t prevU = uniqueCold;
                    BatchInsertOrderedSparse(khPtr, kpPtr, khsPtr, outPtr, keysPtr, orderedPtr, int32_t(coldCnt), hSize);
                    if (c >= row0Chunks && (uniqueCold - prevU) < (int32_t(coldCnt) * 3 / 4)) {
                        skipProbeDense = false;
                    }
                    Sync<HardEvent::S_V>();
                } else {
                    Duplicate(curOut, int32_t(-1), chunk);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                const uint64_t miss0Cnt = VecHash2ProbeCold(
                    tSafe, tA, tB, tH0, tK0, tH1, tTmp1, tTmp2, floats, fSafe,
                    zeros, vCold, vHit0, vMiss0, vTmpM, params, chunk);
                Select(curOut.ReinterpretCast<float>(), vHit0, tH0.ReinterpretCast<float>(),
                       lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, chunk);
                PipeBarrier<PIPE_V>();
                if (miss0Cnt >= uint64_t(chunk * 3 / 4)) {
                    skipProbeDense = true;
                }
                if (miss0Cnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tA, idxChunk, vMiss0.ReinterpretCast<uint32_t>(), true, uint32_t(chunk), params, posCnt);
                    GatherMask(tB, tH0, vMiss0.ReinterpretCast<uint32_t>(), true, uint32_t(chunk), params, posCnt);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto *khPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp2.GetPhyAddr());
                    auto *kpPtr = reinterpret_cast<const __ubuf__ int32_t *>(tA.GetPhyAddr());
                    auto *khsPtr = reinterpret_cast<const __ubuf__ int32_t *>(tB.GetPhyAddr());
                    auto *outPtr = reinterpret_cast<__ubuf__ int32_t *>(curOut.GetPhyAddr());
                    BatchInsertOrderedSparse(khPtr, kpPtr, khsPtr, outPtr, keysPtr, orderedPtr, int32_t(miss0Cnt), hSize);
                    Sync<HardEvent::S_V>();
                }
            }
            Sync<HardEvent::V_MTE3>();
            const int32_t outElems = c + 1 == numChunks ? lastElems : chunk;
            DataCopyPad(stageG[cOff], curOut, DataCopyExtParams{1, uint32_t(outElems * sizeof(int32_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(kOutEv[cur]);
            outBusy[cur] = true;
        }
        if (outBusy[0]) WaitFlag<HardEvent::MTE3_V>(kOutEv[0]);
        if (outBusy[1]) WaitFlag<HardEvent::MTE3_V>(kOutEv[1]);
        Sync<HardEvent::V_S>();
    }

    // Shared PIPE_V helper: map int16 hot-cache slots -> physical block-128 device token indices.
    __aicore__ inline void MapSlotsToDevBlock128Vec(
        LocalTensor<int32_t> dstDev,
        LocalTensor<int16_t> srcSlots16,
        LocalTensor<int32_t> blkTile,
        LocalTensor<int32_t> tmpA,
        LocalTensor<int32_t> tmpB,
        LocalTensor<float> tmpF,
        int32_t nVec) const
    {
        Cast(tmpF, srcSlots16, RoundMode::CAST_NONE, nVec);
        PipeBarrier<PIPE_V>();
        Cast(tmpA, tmpF, RoundMode::CAST_RINT, nVec);
        PipeBarrier<PIPE_V>();
        ShiftRight(tmpB.ReinterpretCast<uint32_t>(), tmpA.ReinterpretCast<uint32_t>(), uint32_t(7), nVec);
        PipeBarrier<PIPE_V>();
        ShiftLeft(dstDev.ReinterpretCast<uint32_t>(), tmpB.ReinterpretCast<uint32_t>(), uint32_t(7), nVec);
        PipeBarrier<PIPE_V>();
        Sub(tmpA, tmpA, dstDev, nVec);
        ShiftLeft(tmpB.ReinterpretCast<uint32_t>(), tmpB.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
        PipeBarrier<PIPE_V>();
        Gather(dstDev, blkTile, tmpB.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
        PipeBarrier<PIPE_V>();
        ShiftLeft(dstDev.ReinterpretCast<uint32_t>(), dstDev.ReinterpretCast<uint32_t>(), uint32_t(7), nVec);
        PipeBarrier<PIPE_V>();
        Add(dstDev, dstDev, tmpA, nVec);
        PipeBarrier<PIPE_V>();
    }

    // The single-core path can compact the int32 indices directly for both
    // the Host gather and rank assignment. Other paths keep int16 indices.
    __aicore__ inline void BuildMissMask512Vec(
        LocalTensor<int32_t> h32, LocalTensor<uint8_t> vNegMask, LocalTensor<int16_t> ordTile16,
        LocalTensor<int32_t> hOff, LocalTensor<int16_t> vGathered, LocalTensor<float> vF)
    {
        Cast(vF, ordTile16, RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();
        Cast(h32, vF, RoundMode::CAST_RINT, 512);
        PipeBarrier<PIPE_V>();
        ShiftLeft(hOff.ReinterpretCast<uint32_t>(), h32.ReinterpretCast<uint32_t>(), uint32_t(1), 512);
        PipeBarrier<PIPE_V>();
        Gather(vGathered.ReinterpretCast<uint16_t>(), values.ReinterpretCast<uint16_t>(),
               hOff.ReinterpretCast<uint32_t>(), 0, uint32_t(512));
        PipeBarrier<PIPE_V>();
        Cast(vF, vGathered, RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();
        CompareScalar(vNegMask, vF, 0.0f, CMPMODE::LT, 512);
        PipeBarrier<PIPE_V>();
    }

    // Shared 512-wide PIPE_V miss-slot filter over ordered hash indices ordTile16[0..512):
    // Gathers values[ordTile16[i]], sets vNegMask where values[h] < 0 (miss), populates h32 with
    // int32 hash indices, and compacts miss hash indices into hFiltered, returning miss count.
    __aicore__ inline uint64_t FilterMissSlots512Vec(
        LocalTensor<uint16_t> hFiltered,
        LocalTensor<int32_t> h32,
        LocalTensor<uint8_t> vNegMask,
        LocalTensor<int16_t> ordTile16,
        LocalTensor<int32_t> hOff,
        LocalTensor<int16_t> vGathered,
        LocalTensor<float> vF,
        const GatherMaskParams &gm16)
    {
        BuildMissMask512Vec(h32, vNegMask, ordTile16, hOff, vGathered, vF);
        uint64_t cnt16 = 0;
        GatherMask(hFiltered, ordTile16.ReinterpretCast<uint16_t>(),
                   vNegMask.ReinterpretCast<uint16_t>(), true, uint32_t(512), gm16, cnt16);
        PipeBarrier<PIPE_V>();
        return cnt16;
    }

    // Shared 4x-unrolled in-UB scatter of miss host tokens into a full hot-tag row in UB.
    __aicore__ inline void ScatterTagsInUb4x(
        __ubuf__ int32_t * __restrict__ tagsUbPtr,
        const __ubuf__ int16_t * __restrict__ slotsPtr,
        const __ubuf__ int32_t * __restrict__ hostsPtr,
        int32_t n) const
    {
        int32_t i = 0;
        for (; i + 3 < n; i += 4) {
            tagsUbPtr[int32_t(slotsPtr[i])]     = hostsPtr[i];
            tagsUbPtr[int32_t(slotsPtr[i + 1])] = hostsPtr[i + 1];
            tagsUbPtr[int32_t(slotsPtr[i + 2])] = hostsPtr[i + 2];
            tagsUbPtr[int32_t(slotsPtr[i + 3])] = hostsPtr[i + 3];
        }
        for (; i < n; ++i) {
            tagsUbPtr[int32_t(slotsPtr[i])] = hostsPtr[i];
        }
    }

    // Shared 4-byte GM scatter flush for small-miss (<= 64) tag updates from 32B-strided scatterStage.
    __aicore__ inline void FlushScatteredTagBatch(
        GlobalTensor<int32_t> &globalTags,
        int64_t tagRowBase,
        LocalTensor<int32_t> scatterStage,
        const __ubuf__ int16_t *slotsPtr,
        int32_t n)
    {
        Sync<HardEvent::S_MTE3>();
        for (int32_t i = 0; i < n; ++i) {
            DataCopyPad(globalTags[tagRowBase + int32_t(slotsPtr[i])], scatterStage[i * 8],
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
        }
        Sync<HardEvent::MTE3_S>();
    }

    struct CoopGroupWorkspace {
        GlobalTensor<int32_t> keysG;
        GlobalTensor<int16_t> valuesG;
        GlobalTensor<int16_t> orderedG;
        GlobalTensor<uint8_t> bitmapG;
        GlobalTensor<uint8_t> occupiedG;
        GlobalTensor<int32_t> p2HitsG;
        GlobalTensor<int16_t> p3EvictG;
        GlobalTensor<int16_t> p3HitsG;
        GlobalTensor<int32_t> metaG;
    };

    // Cooperative Step 2: Parallel 512-wide double-buffered hot-tag scan over contiguous chunks
    // [myChunkOffset .. myChunkOffset + numMyChunks). Preserves ascending slot order across workers
    // and writes packed (slot << 16 | h) hits to ws.p2HitsG plus 64B bitmaps to ws.bitmapG.
    // Note: leader (sub == 0) keeps keys[] hot in UB from Step 1B; worker order[0..512) holds
    // prefetched tag chunk 0 when workerPrefetchedTag0 is true.
    __aicore__ __attribute__((noinline)) void CoopScanTagsVec(
        CoopGroupWorkspace &ws,
        GlobalTensor<int32_t> &globalTags,
        int64_t tagRowBase,
        int32_t sub,
        int32_t s2K,
        int32_t myChunkOffset,
        int32_t numMyChunks,
        bool workerPrefetchedTag0)
    {
        if (numMyChunks > 0 && sub > 0) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(keys, ws.keysG[0],
                        DataCopyExtParams{1, uint32_t(hashSize * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }

        constexpr int32_t p2Chunk = 512;
        int32_t totalSubHits = 0;
        int32_t holeCount = 0;
        if (numMyChunks > 0) {
            constexpr int32_t p2MaskHalf = p2Chunk / 16;
            constexpr int32_t p2MaskWords = p2MaskHalf / 2;
            LocalTensor<int32_t> tagBufs[2] = {order[0], order[p2Chunk]};
            auto tSafe = order[2 * p2Chunk];
            auto tA = order[3 * p2Chunk];
            auto tB = order[4 * p2Chunk];
            auto tH0 = order[5 * p2Chunk];
            auto tK0 = order[6 * p2Chunk];
            auto tH1 = order[7 * p2Chunk];
            auto tTmp1 = order[8 * p2Chunk];
            auto tTmp2 = order[9 * p2Chunk];
            auto floats = order[10 * p2Chunk].ReinterpretCast<float>();
            auto idxTile = order[11 * p2Chunk];
            const int32_t mOff = 12 * p2Chunk;
            auto vPosMask = order[mOff + 0 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vExact0 = order[mOff + 1 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vColl0 = order[mOff + 2 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vExact1 = order[mOff + 3 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vColl1 = order[mOff + 4 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vTmpMask = order[mOff + 5 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto fSafe = extra[0].ReinterpretCast<float>();
            auto tZeros = extra[p2Chunk];
            auto collOutBuf = extra[2 * p2Chunk];
            const int64_t wsP2Base = int64_t(myChunkOffset) * p2Chunk;

            CreateVecIndex(idxTile, int32_t(0), uint32_t(p2Chunk));
            Duplicate(tZeros, int32_t(0), p2Chunk);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_MTE2>();

            GatherMaskParams gParams;
            gParams.repeatTimes = 1;
            gParams.src0BlockStride = 1;
            gParams.src0RepeatStride = 8;
            gParams.src1RepeatStride = 8;

            const int32_t hSize = hashSize;
            auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
            static constexpr event_t kPingEv[2] = {EVENT_ID4, EVENT_ID5};

            if (!workerPrefetchedTag0) {
                DataCopyPad(tagBufs[0], globalTags[tagRowBase + int64_t(myChunkOffset) * p2Chunk],
                            DataCopyExtParams{1, uint32_t(p2Chunk * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(kPingEv[0]);

            for (int32_t ci = 0; ci < numMyChunks; ++ci) {
                const int32_t cur = ci & 1;
                const int32_t nxt = cur ^ 1;
                // Contiguous chunks guarantee strictly ascending slot order across chunks and workers!
                const int32_t c = myChunkOffset + ci;
                const int32_t base = c * p2Chunk;

                if (ci + 1 < numMyChunks) {
                    if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(kPingEv[nxt]);
                    const int32_t cNxt = myChunkOffset + ci + 1;
                    DataCopyPad(tagBufs[nxt], globalTags[tagRowBase + int64_t(cNxt) * p2Chunk],
                                DataCopyExtParams{1, uint32_t(p2Chunk * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kPingEv[cur]);
                auto curTags = tagBufs[cur];

                Cast(floats, curTags, RoundMode::CAST_NONE, p2Chunk);
                Max(tSafe, curTags, tZeros, p2Chunk);
                PipeBarrier<PIPE_V>();
                if (ci + 2 < numMyChunks) SetFlag<HardEvent::V_MTE2>(kPingEv[cur]);
                CompareScalar(vPosMask, floats, 0.0f, CMPMODE::GE, p2Chunk);
                const uint64_t coll1Cnt = VecHash2ProbeTags(
                    tSafe, tA, tB, tH0, tK0, tH1, tTmp1, tTmp1, floats, fSafe, tZeros,
                    vPosMask, vExact0, vColl0, vExact1, vColl1, vTmpMask, gParams, p2Chunk);

                // 100% PIPE_V hit packing: packed[i] = ((base + idxTile[i]) << 16) | tH0[i]
                Adds(tA, idxTile, base, p2Chunk);
                PipeBarrier<PIPE_V>();
                ShiftLeft(tA.ReinterpretCast<uint32_t>(), tA.ReinterpretCast<uint32_t>(), uint32_t(16), p2Chunk);
                PipeBarrier<PIPE_V>();
                Or(tA.ReinterpretCast<uint16_t>(), tA.ReinterpretCast<uint16_t>(),
                   tH0.ReinterpretCast<uint16_t>(), p2Chunk * 2);
                PipeBarrier<PIPE_V>();
                uint64_t hitCnt = 0;
                GatherMask(tB, tA, vExact0.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, hitCnt);
                // Count valid tags while the mask is live. Collision handling
                // reuses tTmp2 only after the vector barrier below.
                if (d.ages) {
                    uint64_t live = 0;
                    GatherMask(tTmp2, idxTile, vPosMask.ReinterpretCast<uint32_t>(),
                               true, uint32_t(p2Chunk), gParams, live);
                    holeCount += p2Chunk - int32_t(live);
                }
                PipeBarrier<PIPE_V>();
                if (hitCnt > 0) {
                    Sync<HardEvent::V_MTE3>();
                    DataCopyPad(ws.p2HitsG[wsP2Base + totalSubHits], tB,
                                DataCopyExtParams{1, uint32_t(hitCnt * sizeof(int32_t)), 0, 0, 0});
                    totalSubHits += int32_t(hitCnt);
                }

                if (coll1Cnt > 0) {
                    uint64_t pCnt = 0;
                    GatherMask(tTmp2, idxTile, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, pCnt);
                    GatherMask(tK0, tH1, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, pCnt);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto *chPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp1.GetPhyAddr());
                    auto *cpPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp2.GetPhyAddr());
                    auto *csPtr = reinterpret_cast<const __ubuf__ int32_t *>(tK0.GetPhyAddr());
                    auto *bmPtr = reinterpret_cast<__ubuf__ uint32_t *>(vExact0.GetPhyAddr());
                    auto *coPtr = reinterpret_cast<__ubuf__ int32_t *>(collOutBuf.GetPhyAddr());
                    const int32_t cCnt = int32_t(coll1Cnt);
                    int32_t resolvedC = 0;
                    for (int32_t i = 0; i < cCnt; ++i) {
                        int32_t hStart = csPtr[i] + 1;
                        if (hStart == hSize) hStart = 0;
                        const int32_t h = LookupFindAt(chPtr[i], hStart, keysPtr, hSize);
                        if (h >= 0) {
                            const int32_t local = cpPtr[i];
                            bmPtr[local >> 5] |= (uint32_t(1) << (local & 31));
                            coPtr[resolvedC++] = ((base + local) << 16) | h;
                        }
                    }
                    Sync<HardEvent::S_MTE3>();
                    if (resolvedC > 0) {
                        DataCopyPad(ws.p2HitsG[wsP2Base + totalSubHits], collOutBuf,
                                    DataCopyExtParams{1, uint32_t(resolvedC * sizeof(int32_t)), 0, 0, 0});
                        totalSubHits += resolvedC;
                    }
                } else {
                    Sync<HardEvent::V_MTE3>();
                }
                if (d.ages) {
                    DataCopyPad(ws.occupiedG[c * 64], vPosMask, DataCopyExtParams{1, 64, 0, 0, 0});
                }
                DataCopyPad(ws.bitmapG[c * 64], vExact0, DataCopyExtParams{1, uint32_t(64), 0, 0, 0});
                Sync<HardEvent::MTE3_V>();
            }
        }
        if (sub < s2K) {
            auto mBuf = io[0];
            mBuf.SetValue(0, totalSubHits);
            const bool reportHoles = d.ages != 0;
            if (reportHoles) {
                // OR across shards to distinguish empty-only candidates from mixed rows.
                const bool liveNonHit = holeCount + totalSubHits < numMyChunks * p2Chunk;
                mBuf.SetValue(1, int32_t(holeCount != 0) | (int32_t(liveNonHit) << 1));
            }
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(ws.metaG[64 + sub * 16 + 1], mBuf,
                        DataCopyExtParams{1, uint32_t((reportHoles ? 2 : 1) * sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        }
    }

    // Cooperative Step 3 (leader sub == 0): Reverse-order 4x branchless hit merge into values[]
    // + 512-wide PIPE_V miss extraction into ws.orderedG[0..misses) + ws.valuesG export.
    // Leaves values[] hot in leader UB for Step 4 CoopEmitRows.
    __aicore__ __attribute__((noinline)) void CoopMergeAndExtractMisses(
        CoopGroupWorkspace &ws,
        int32_t s2K,
        int32_t s2Q,
        int32_t s2Rem)
    {
        Duplicate(values, int16_t(-1), hashSize);
        PipeBarrier<PIPE_V>();
        DataCopyPad(order[0], ws.metaG[64], DataCopyExtParams{1, uint32_t(s2K * 16 * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();
        int32_t activeCnt = 0;
        for (int32_t s = 0; s < s2K; ++s) {
            const int32_t cVal = order.GetValue(s * 16 + 1);
            if (cVal > 0) {
                io.SetValue(activeCnt * 2 + 0, s);
                io.SetValue(activeCnt * 2 + 1, cVal);
                ++activeCnt;
            }
        }
        auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
        int32_t uniqueHits = 0, totalHits = 0;
        constexpr int32_t kMergeChunk = 2048;
        LocalTensor<int32_t> mergeBufs[2] = {order[0], order[kMergeChunk]};
        int32_t taskCnt = 0;
        for (int32_t ai = 0; ai < activeCnt; ++ai) {
            const int32_t s = io.GetValue(ai * 2 + 0);
            const int32_t cnt = io.GetValue(ai * 2 + 1);
            const int32_t sOff = s < s2Rem ? s * (s2Q + 1) : s2Rem * (s2Q + 1) + (s - s2Rem) * s2Q;
            const int32_t wsP2Base32 = sOff * 512;
            for (int32_t off = 0; off < cnt; off += kMergeChunk) {
                const int32_t n = cnt - off < kMergeChunk ? cnt - off : kMergeChunk;
                io.SetValue(64 + taskCnt * 2 + 0, wsP2Base32 + off);
                io.SetValue(64 + taskCnt * 2 + 1, n);
                totalHits += n;
                ++taskCnt;
            }
        }
        if (taskCnt > 0) {
            // Process tasks & elements in REVERSE slot order -> blind 4x store with ZERO loads/branches!
            // Exact min-slot semantics even if duplicate tags exist in globalTags.
            static constexpr event_t kMgEv[2] = {EVENT_ID0, EVENT_ID1};
            Sync<HardEvent::S_MTE2>();
            const int32_t lastIdx = taskCnt - 1;
            DataCopyPad(mergeBufs[0], ws.p2HitsG[io.GetValue(64 + lastIdx * 2)],
                        DataCopyExtParams{1, uint32_t(io.GetValue(64 + lastIdx * 2 + 1) * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(kMgEv[0]);
            for (int32_t step = 0; step < taskCnt; ++step) {
                const int32_t ti = taskCnt - 1 - step;
                const int32_t cur = step & 1;
                const int32_t nxt = cur ^ 1;
                if (step + 1 < taskCnt) {
                    if (step >= 1) WaitFlag<HardEvent::S_MTE2>(kMgEv[nxt]);
                    const int32_t tiNxt = ti - 1;
                    DataCopyPad(mergeBufs[nxt], ws.p2HitsG[io.GetValue(64 + tiNxt * 2)],
                                DataCopyExtParams{1, uint32_t(io.GetValue(64 + tiNxt * 2 + 1) * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(kMgEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_S>(kMgEv[cur]);
                const int32_t n = io.GetValue(64 + ti * 2 + 1);
                auto *mp = reinterpret_cast<const __ubuf__ uint32_t *>(mergeBufs[cur].GetPhyAddr());
                int32_t i = n - 1;
                for (; i >= 3; i -= 4) {
                    const uint32_t p0 = mp[i], p1 = mp[i - 1], p2 = mp[i - 2], p3 = mp[i - 3];
                    valuesPtr[p0 & 0xFFFFU] = int16_t(p0 >> 16);
                    valuesPtr[p1 & 0xFFFFU] = int16_t(p1 >> 16);
                    valuesPtr[p2 & 0xFFFFU] = int16_t(p2 >> 16);
                    valuesPtr[p3 & 0xFFFFU] = int16_t(p3 >> 16);
                }
                for (; i >= 0; --i) {
                    const uint32_t p = mp[i];
                    valuesPtr[p & 0xFFFFU] = int16_t(p >> 16);
                }
                if (step + 2 < taskCnt) SetFlag<HardEvent::S_MTE2>(kMgEv[cur]);
            }
        }

        // Single PIPE_V pass over ordBuf[0..uniqueCold) extracts misses AND computes exact uniqueHits!
        auto ordBuf = order.ReinterpretCast<int16_t>();
        auto missHashBuf = extra.ReinterpretCast<int16_t>();
        Sync<HardEvent::S_MTE2>();
        DataCopyPad(ordBuf, ws.orderedG[0],
                    DataCopyExtParams{1, uint32_t(uniqueCold * sizeof(int16_t)), 0, 0, 0},
                    DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        auto *ordPtr = reinterpret_cast<const __ubuf__ int16_t *>(ordBuf.GetPhyAddr());
        auto *mhPtr = reinterpret_cast<__ubuf__ int16_t *>(missHashBuf.GetPhyAddr());
        int32_t mFound = 0;
        const int32_t mScratchBase = orderWords - 2624;
        if (totalHits == 0) {
            // 100% miss fast path: ws.orderedG already holds exact missHashIdx = ordBuf!
            int32_t i = 0;
            for (; i + 3 < uniqueCold; i += 4) {
                valuesPtr[int32_t(ordPtr[i])]     = int16_t(-(i + 2));
                valuesPtr[int32_t(ordPtr[i + 1])] = int16_t(-(i + 3));
                valuesPtr[int32_t(ordPtr[i + 2])] = int16_t(-(i + 4));
                valuesPtr[int32_t(ordPtr[i + 3])] = int16_t(-(i + 5));
            }
            for (; i < uniqueCold; ++i) {
                valuesPtr[int32_t(ordPtr[i])] = int16_t(-(i + 2));
            }
            mFound = uniqueCold;
        } else if (uniqueCold <= extraWords * 2 && uniqueCold <= mScratchBase * 2) {
            auto h32 = order[mScratchBase + 0];
            auto hOff = order[mScratchBase + 512];
            auto vGathered = order[mScratchBase + 1024].ReinterpretCast<int16_t>();
            auto vF = order[mScratchBase + 1536].ReinterpretCast<float>();
            auto hFiltered = order[mScratchBase + 2048].ReinterpretCast<uint16_t>();
            auto vNegMask = order[mScratchBase + 2560].ReinterpretCast<uint8_t>();
            GatherMaskParams gm16;
            gm16.repeatTimes = 1;
            gm16.src0BlockStride = 1;
            gm16.src0RepeatStride = 8;
            gm16.src1RepeatStride = 8;
            const int32_t vecU = (uniqueCold / 512) * 512;
            Sync<HardEvent::S_V>();
            for (int32_t off = 0; off < vecU; off += 512) {
                const uint64_t cnt16 = FilterMissSlots512Vec(
                    hFiltered, h32, vNegMask, ordBuf[off], hOff, vGathered, vF, gm16);
                if (cnt16 > 0) {
                    Sync<HardEvent::V_S>();
                    auto *hfPtr = reinterpret_cast<const __ubuf__ int16_t *>(hFiltered.GetPhyAddr());
                    const int32_t n = int32_t(cnt16);
                    int32_t mf = mFound;
                    int32_t i = 0;
                    for (; i + 3 < n; i += 4) {
                        const int32_t h0 = int32_t(hfPtr[i]),     h1 = int32_t(hfPtr[i + 1]),
                                      h2 = int32_t(hfPtr[i + 2]), h3 = int32_t(hfPtr[i + 3]);
                        valuesPtr[h0] = int16_t(-(mf + 2)); mhPtr[mf]     = int16_t(h0);
                        valuesPtr[h1] = int16_t(-(mf + 3)); mhPtr[mf + 1] = int16_t(h1);
                        valuesPtr[h2] = int16_t(-(mf + 4)); mhPtr[mf + 2] = int16_t(h2);
                        valuesPtr[h3] = int16_t(-(mf + 5)); mhPtr[mf + 3] = int16_t(h3);
                        mf += 4;
                    }
                    for (; i < n; ++i) {
                        const int32_t h = int32_t(hfPtr[i]);
                        valuesPtr[h] = int16_t(-(mf + 2));
                        mhPtr[mf++] = int16_t(h);
                    }
                    mFound = mf;
                    Sync<HardEvent::S_V>();
                }
            }
            Sync<HardEvent::V_S>();
            int32_t mf = mFound;
            for (int32_t i = vecU; i < uniqueCold; ++i) {
                const int32_t h = int32_t(ordPtr[i]);
                if (valuesPtr[h] < 0) {
                    valuesPtr[h] = int16_t(-(mf + 2));
                    mhPtr[mf++] = int16_t(h);
                }
            }
            mFound = mf;
            if (mFound > 0) {
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(ws.orderedG[0], missHashBuf,
                            DataCopyExtParams{1, uint32_t(mFound * sizeof(int16_t)), 0, 0, 0});
            }
        } else {
            int32_t chunkPos = 0, gmOff = 0;
            constexpr int32_t kFlushCap = 4096;
            for (int32_t i = 0; i < uniqueCold; ++i) {
                const int32_t h = int32_t(ordPtr[i]);
                if (valuesPtr[h] < 0) {
                    valuesPtr[h] = int16_t(-(mFound + 2));
                    mhPtr[chunkPos++] = int16_t(h);
                    ++mFound;
                    if (chunkPos == kFlushCap) {
                        Sync<HardEvent::S_MTE3>();
                        DataCopyPad(ws.orderedG[gmOff], missHashBuf,
                                    DataCopyExtParams{1, uint32_t(kFlushCap * sizeof(int16_t)), 0, 0, 0});
                        Sync<HardEvent::MTE3_S>();
                        gmOff += kFlushCap;
                        chunkPos = 0;
                    }
                }
            }
            if (chunkPos > 0) {
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(ws.orderedG[gmOff], missHashBuf,
                            DataCopyExtParams{1, uint32_t(chunkPos * sizeof(int16_t)), 0, 0, 0});
            }
        }
        misses = mFound;
        uniqueHits = uniqueCold - misses;

        auto mBuf = io[0];
        mBuf.SetValue(0, uniqueHits);
        mBuf.SetValue(1, totalHits);
        mBuf.SetValue(2, misses);
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(ws.valuesG[0], values,
                    DataCopyExtParams{1, uint32_t(hashSize * sizeof(int16_t)), 0, 0, 0});
        DataCopyPad(ws.metaG[3], mBuf, DataCopyExtParams{1, uint32_t(3 * sizeof(int32_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>();
    }

    // Store the length of the queue suffix with age <= a, for a < P.
    // Invalidated slots do not shift a boundary until the next partition.
    // Each worker counts only its intersection with each aged suffix.
    struct AgeSuffixes {
        int32_t cut[kMaxBoundaryAge];
        int32_t count[kMaxBoundaryAge];
        int32_t invalid[kMaxBoundaryAge];
        int32_t next;  // highest threshold whose cut has not yet been visited
    };

    __aicore__ inline void LoadSuffixes(AgeSuffixes &suffixes, int32_t steps)
    {
        auto lengths = io[kSuffixOffset].ReinterpretCast<int16_t>();
        GlobalTensor<int16_t> src;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.ages));
        // The caller fences scratch reuse. io[0:224] can receive up to 14 tag summaries
        // in the same MTE2 batch. Keep the 32-byte suffix block disjoint.
        DataCopyPad(lengths, src[int64_t(state) * kBoundaryStride], DataCopyExtParams{1, 32, 0, 0, 0},
                    DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        suffixes.next = int32_t(d.probationAge) - 1;
        for (int32_t a = 0; a < int32_t(d.probationAge); ++a) {
            suffixes.cut[a] = a < steps ? hot : hot - lengths.GetValue(a - steps);
            suffixes.count[a] = 0;
            suffixes.invalid[a] = 0;
        }
    }

    __aicore__ inline int32_t CountMaskBits(uint32_t word)
    {
        return static_cast<int32_t>(AscendC::ScalarGetCountOfValue<1>(word));
    }

    // Reuse the clamped indices and bit LUT from PartitionLru512Vec.
    // hitMask is dead here. Keep missMask intact for suffix ranks.
    __aicore__ inline void GatherOccupiedMask(LocalTensor<uint16_t> occupied, LocalTensor<int32_t> slot32,
                                             LocalTensor<int32_t> byteOff, LocalTensor<uint16_t> w16,
                                             LocalTensor<uint16_t> b16, LocalTensor<float> slotF,
                                             LocalTensor<uint8_t> mask)
    {
        auto offsets = byteOff.ReinterpretCast<uint32_t>();
        ShiftRight(offsets, slot32.ReinterpretCast<uint32_t>(), uint32_t(4), 512);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offsets, offsets, uint32_t(1), 512);
        PipeBarrier<PIPE_V>();
        Gather(w16, occupied, offsets, 0, uint32_t(512));
        PipeBarrier<PIPE_V>();
        And(w16, w16, b16, 512);
        PipeBarrier<PIPE_V>();
        Cast(slotF, w16.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, slotF, 0.0f, CMPMODE::NE, 512);
        PipeBarrier<PIPE_V>();
    }

    // Check the whole shard in queue order. A hole after any live slot
    // (even a hit) forces the stable partition fallback for this shard.
    __aicore__ inline int32_t ExtendHolePrefix(LocalTensor<uint32_t> occupied, int32_t offset, int32_t prefix)
    {
        for (int32_t i = 0; i < 16; ++i) {
            const uint32_t holes = ~occupied.GetValue(i);
            if (!holes) continue;
            if (prefix != offset + i * 32 || (holes & (holes + 1U))) return -1;
            prefix += holes == 0xffffffffU ? 32 : CountMaskBits(holes);
        }
        return prefix;
    }

    // Record each cut's rank once in the stable non-hit stream. All-hit
    // tiles contribute zero and can be skipped even if a cut falls inside one.
    __aicore__ inline int32_t NonHitPrefix(LocalTensor<uint32_t> bits, int32_t offset, int32_t nonHits)
    {
        if (offset <= 0) return 0;
        if (nonHits == 512) return offset;
        // Count the shorter side. Never shift a 32-bit word by 32.
        const int32_t word = offset / 32;
        const int32_t bit = offset % 32;
        if (offset <= 256) {
            int32_t n = 0;
            for (int32_t i = 0; i < word; ++i) n += CountMaskBits(bits.GetValue(i));
            if (bit) n += CountMaskBits(bits.GetValue(word) & ((1U << bit) - 1));
            return n;
        }
        int32_t n = CountMaskBits(bits.GetValue(word) >> bit);
        for (int32_t i = word + 1; i < 16; ++i) n += CountMaskBits(bits.GetValue(i));
        return nonHits - n;
    }

    __aicore__ inline void CountSuffixTile(AgeSuffixes &suffixes, LocalTensor<uint8_t> missMask,
                                           int32_t base, int32_t nonHits, int32_t preceding)
    {
        if (!nonHits) return;
        int32_t a = suffixes.next;
        while (a >= 0 && suffixes.cut[a] < base + 512) {
            const int32_t cut = suffixes.cut[a];
            const int32_t rank = preceding + NonHitPrefix(missMask.ReinterpretCast<uint32_t>(), cut - base, nonHits);
            do {
                suffixes.count[a--] = rank;
            } while (a >= 0 && suffixes.cut[a] == cut);
        }
        suffixes.next = a;
    }

    __aicore__ inline void FinishSuffixRanks(AgeSuffixes &suffixes, int32_t nonHits)
    {
        // Unvisited cuts lie after the last non-hit of this shard and stay zero.
        for (int32_t a = suffixes.next + 1; a < int32_t(d.probationAge); ++a) {
            suffixes.count[a] = nonHits - suffixes.count[a];
        }
    }

    // The first prefix holes overlap each original suffix by a single interval.
    // Later invalidations are still checked against the unmodified suffix counts.
    __aicore__ inline void ExcludePrefix(AgeSuffixes &suffixes, int32_t count, int32_t prefix)
    {
        const int32_t tail = count - prefix;
        for (int32_t a = int32_t(d.probationAge) - 1; a >= 0; --a) {
            const int32_t overlap = suffixes.count[a] - tail;
            if (overlap <= 0) break;
            suffixes.invalid[a] += overlap;
        }
    }

    __aicore__ inline void ExcludeHole(AgeSuffixes &suffixes, int32_t fromEnd)
    {
        // Stable non-hit compaction preserves suffix membership. Use the
        // original counts for all holes, even when multiple cuts coincide.
        for (int32_t a = int32_t(d.probationAge) - 1; a >= 0; --a) {
            if (fromEnd > suffixes.count[a]) break;
            ++suffixes.invalid[a];
        }
    }

    __aicore__ inline int32_t LiveSuffix(const AgeSuffixes &suffixes, int32_t age)
    {
        return age < 0 ? 0 : suffixes.count[age] - suffixes.invalid[age];
    }

    __aicore__ inline void SaveSuffixes(int32_t hits, int32_t workers, const AgeSuffixes *single)
    {
        auto lengths = io[kSuffixOffset].ReinterpretCast<int16_t>();
        const int32_t remaining = hot - hits - misses;
        for (int32_t a = 0; a < int32_t(d.probationAge); ++a) {
            int32_t young = single ? LiveSuffix(*single, a) : 0;
            for (int32_t w = 0; w < workers; ++w) young += io.GetValue(16 + w * 16 + 5 + a);
            // Victims remove a prefix, refills have age P, and all hits join every suffix.
            lengths.SetValue(a, int16_t(hits + (young < remaining ? young : remaining)));
        }
        for (int32_t a = int32_t(d.probationAge); a < kBoundaryStride; ++a) lengths.SetValue(a, int16_t(0));
        Store(d.ages, int64_t(state) * kBoundaryStride, lengths, kBoundaryStride);
    }

    // Stable partition by the validity bits produced in Step 2. The first
    // invalid run is already in place. Move only holes after the first live slot.
    __aicore__ inline int32_t PackHoles(LocalTensor<int16_t> slots, LocalTensor<uint32_t> occupied,
                                       int32_t count, AgeSuffixes &suffixes)
    {
        auto holes = order.ReinterpretCast<int16_t>();
        int32_t prefix = 0, n = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t slot = slots.GetValue(i);
            if (!(occupied.GetValue(slot / 32) & (uint32_t(1) << (slot % 32)))) {
                if (i != prefix) ExcludeHole(suffixes, count - i);
                if (i == prefix) ++prefix;
                else holes.SetValue(n++, int16_t(slot));
            } else if (n) {
                slots.SetValue(i - n, int16_t(slot));
            }
        }
        if (prefix) ExcludePrefix(suffixes, count, prefix);
        if (n) {
            for (int32_t i = count - n; i > prefix; --i) {
                slots.SetValue(i + n - 1, slots.GetValue(i - 1));
            }
            for (int32_t i = 0; i < n; ++i) slots.SetValue(prefix + i, holes.GetValue(i));
        }
        return prefix + n;
    }

    // Cooperative Step 3 (worker w = sub - 1 in 0..p3W-1): Parallel 512-wide PIPE_V PartitionLru512Vec.
    // When fitsFullUb is true (lruInUb == true), evStage16 (keys[]) and htStage16 (values[]) remain
    // resident in worker UB across Barrier 4 so CoopWriteLruSlice writes directly from UB to globalLru.
    __aicore__ __attribute__((noinline)) void CoopPartitionLruWorker(
        CoopGroupWorkspace &ws,
        int32_t w,
        int32_t p3W,
        int32_t totalLruChunks,
        int32_t tagWorkers,
        bool &lruInUb,
        int32_t &lruSubHits,
        int32_t &lruSubEvict, int32_t &emptySlots, int32_t &ageSteps)
    {
        const int32_t cStart = (w * totalLruChunks) / p3W;
        const int32_t cEnd = ((w + 1) * totalLruChunks) / p3W;
        const int32_t myLruChunks = cEnd - cStart;
        AgeSuffixes suffixes;
        int32_t hSub = 0, mSub = 0, errSub = 0;
        constexpr int32_t p3Chunk = 512;
        const int32_t hitBitmapBytes = ((hot + 255) / 256) * 32;
        auto hitBitmap16 = extra[0].ReinterpretCast<uint16_t>();
        auto bitLut16 = extra[1024].ReinterpretCast<uint16_t>();
        // extra[] offsets in int32 words. Hit and occupancy each need <= 1024.
        auto occupied = extra[1040].ReinterpretCast<uint8_t>();
        // Barrier 3 publishes the summaries. Slots in one queue shard can
        // reference any physical tag shard, so all workers must agree.
        bool needHoles = false, onlyHoles = false, countCuts = false;
        int32_t prefix = 0;
        if (d.ages) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(io, ws.metaG[64], DataCopyExtParams{1, uint32_t(tagWorkers * 16 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            const int32_t pending = Read<int32_t>(d.pendingAge, int64_t(state) * kPendingAgeStride);
            ageSteps = pending < INT16_MAX ? pending + 1 : INT16_MAX;
            LoadSuffixes(suffixes, ageSteps);
            int32_t flags = 0;
            for (int32_t t = 0; t < tagWorkers; ++t) flags |= io.GetValue(t * 16 + 2);
            onlyHoles = flags == 1;
            needHoles = flags == 3;
            // Only suffix cuts inside this shard need a rank from the tile mask.
            while (suffixes.next >= 0 && suffixes.cut[suffixes.next] <= cStart * p3Chunk) --suffixes.next;
            countCuts = !onlyHoles && suffixes.next >= 0 && suffixes.cut[suffixes.next] < cEnd * p3Chunk;
        }
        const int32_t evCap = hashSize * 2;
        const int32_t htCap = valuesBytes / 2;
        const int32_t myMaxSlots = myLruChunks * p3Chunk;
        const bool fitsFullUb = (myMaxSlots <= evCap) && (myMaxSlots <= htCap);
        auto evStage16 = keys[0].ReinterpretCast<int16_t>();
        auto htStage16 = values;
        auto *evStagePtr = reinterpret_cast<__ubuf__ int16_t *>(evStage16.GetPhyAddr());
        auto *htStagePtr = reinterpret_cast<__ubuf__ int16_t *>(htStage16.GetPhyAddr());
        int32_t evBufCnt = 0, htBufCnt = 0;

        // RPLRU packs holes over the full shard in UB. Report a capacity
        // failure through worker metadata so all cores still reach barrier 4.
        if (d.ages && !fitsFullUb) {
            errSub = 1;
        } else if (myLruChunks > 0) {
            LocalTensor<int16_t> lruBufs[2] = {
                order[0].ReinterpretCast<int16_t>(),
                order[256].ReinterpretCast<int16_t>()
            };
            auto slot32 = order[512];
            auto tmp32 = order[1024];
            auto byteOff = order[1536];
            auto slotF = order[2048].ReinterpretCast<float>();
            auto w16 = order[2560].ReinterpretCast<uint16_t>();
            auto b16 = order[2816].ReinterpretCast<uint16_t>();
            auto hitOut16 = order[3072].ReinterpretCast<uint16_t>();
            auto missOut16 = order[3328].ReinterpretCast<uint16_t>();
            auto minV = order[3584].ReinterpretCast<int16_t>();
            auto maxV = order[3840].ReinterpretCast<int16_t>();
            auto hitMask = order[4096].ReinterpretCast<uint8_t>();
            auto missMask = order[4112].ReinterpretCast<uint8_t>();

            for (int32_t bi = 0; bi < 16; ++bi) {
                bitLut16.SetValue(bi, uint16_t(1U << bi));
            }
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(hitBitmap16.ReinterpretCast<uint8_t>(), ws.bitmapG[0],
                        DataCopyExtParams{1, uint32_t(hitBitmapBytes), 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            if (needHoles) {
                DataCopyPad(occupied, ws.occupiedG[0], DataCopyExtParams{1, uint32_t(hitBitmapBytes), 0, 0, 0},
                            DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            }
            Duplicate(minV, int16_t(hot), p3Chunk);
            Duplicate(maxV, int16_t(-1), p3Chunk);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::MTE2_V>();

            GlobalTensor<int16_t> globalLru;
            globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]));
            const int64_t lruRowBase = int64_t(state) * hot;
            const int64_t wsSliceBase = int64_t(cStart) * p3Chunk;

            GatherMaskParams gParams16;
            gParams16.repeatTimes = 1;
            gParams16.src0BlockStride = 1;
            gParams16.src0RepeatStride = 8;
            gParams16.src1RepeatStride = 8;

            static constexpr event_t kPingEv[2] = {EVENT_ID4, EVENT_ID5};
            DataCopyPad(lruBufs[0], globalLru[lruRowBase + wsSliceBase],
                        DataCopyExtParams{1, uint32_t(p3Chunk * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kPingEv[0]);

            for (int32_t ci = 0; ci < myLruChunks; ++ci) {
                const int32_t cur = ci & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t base = (cStart + ci) * p3Chunk;
                if (ci + 1 < myLruChunks) {
                    if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(kPingEv[nxt]);
                    DataCopyPad(lruBufs[nxt], globalLru[lruRowBase + base + p3Chunk],
                                DataCopyExtParams{1, uint32_t(p3Chunk * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kPingEv[cur]);
                auto curLru = lruBufs[cur];
                uint64_t hitCnt = 0, missCnt = 0;
                PartitionLru512Vec(
                    curLru, hitBitmap16, bitLut16, slot32, tmp32, byteOff, slotF,
                    w16, b16, hitOut16, missOut16, minV, maxV, hitMask, missMask,
                    gParams16, hitCnt, missCnt);
                const bool checkPrefix = needHoles && prefix >= 0;
                if (checkPrefix) {
                    GatherOccupiedMask(occupied.ReinterpretCast<uint16_t>(), slot32, byteOff, w16, b16, slotF, hitMask);
                }
                if (ci + 2 < myLruChunks) SetFlag<HardEvent::V_MTE2>(kPingEv[cur]);

                const int32_t hc = int32_t(hitCnt);
                const int32_t mc = int32_t(missCnt);
                if (fitsFullUb) {
                    Sync<HardEvent::V_S>();
                    if (checkPrefix) prefix = ExtendHolePrefix(hitMask.ReinterpretCast<uint32_t>(), ci * p3Chunk, prefix);
                    if (mc > 0) {
                        if (countCuts) CountSuffixTile(suffixes, missMask, base, mc, mSub);
                        CopyInt16Fast(evStagePtr + mSub,
                                      reinterpret_cast<const __ubuf__ int16_t *>(missOut16.GetPhyAddr()), mc);
                        mSub += mc;
                    }
                    if (hc > 0) {
                        CopyInt16Fast(htStagePtr + hSub,
                                      reinterpret_cast<const __ubuf__ int16_t *>(hitOut16.GetPhyAddr()), hc);
                        hSub += hc;
                    }
                    Sync<HardEvent::S_V>();
                } else {
                    Sync<HardEvent::V_S>();
                    if (mc > 0) {
                        if (evBufCnt + mc > evCap) {
                            Sync<HardEvent::S_MTE3>();
                            DataCopyPad(ws.p3EvictG[wsSliceBase + mSub - evBufCnt], evStage16,
                                        DataCopyExtParams{1, uint32_t(evBufCnt * sizeof(int16_t)), 0, 0, 0});
                            Sync<HardEvent::MTE3_S>();
                            evBufCnt = 0;
                        }
                        CopyInt16Fast(evStagePtr + evBufCnt,
                                      reinterpret_cast<const __ubuf__ int16_t *>(missOut16.GetPhyAddr()), mc);
                        evBufCnt += mc;
                        mSub += mc;
                    }
                    if (hc > 0) {
                        if (htBufCnt + hc > htCap) {
                            Sync<HardEvent::S_MTE3>();
                            DataCopyPad(ws.p3HitsG[wsSliceBase + hSub - htBufCnt], htStage16,
                                        DataCopyExtParams{1, uint32_t(htBufCnt * sizeof(int16_t)), 0, 0, 0});
                            Sync<HardEvent::MTE3_S>();
                            htBufCnt = 0;
                        }
                        CopyInt16Fast(htStagePtr + htBufCnt,
                                      reinterpret_cast<const __ubuf__ int16_t *>(hitOut16.GetPhyAddr()), hc);
                        htBufCnt += hc;
                        hSub += hc;
                    }
                    Sync<HardEvent::S_V>();
                }
            }

            // Validate slot bounds [0, hot - 1] via PIPE_V Cast+ReduceMin/Max (fp32 exact for int16)
            if (!ValidateLruMinMax512Vec(minV, maxV, slotF, slot32)) {
                errSub = 1;
            }

            Sync<HardEvent::S_MTE3>();
            if (fitsFullUb) {
                // The age worker publishes its reordered victims before barrier 4.
                if (!d.ages && mSub > 0) {
                    DataCopyPad(ws.p3EvictG[wsSliceBase], evStage16,
                                DataCopyExtParams{1, uint32_t(mSub * sizeof(int16_t)), 0, 0, 0});
                }
                lruInUb = true;
            } else {
                if (evBufCnt > 0) {
                    DataCopyPad(ws.p3EvictG[wsSliceBase + mSub - evBufCnt], evStage16,
                                DataCopyExtParams{1, uint32_t(evBufCnt * sizeof(int16_t)), 0, 0, 0});
                }
                if (htBufCnt > 0) {
                    DataCopyPad(ws.p3HitsG[wsSliceBase + hSub - htBufCnt], htStage16,
                                DataCopyExtParams{1, uint32_t(htBufCnt * sizeof(int16_t)), 0, 0, 0});
                }
            }
            lruSubHits = hSub;
            lruSubEvict = mSub;
        } else {
            lruInUb = true;
        }
        int32_t older = 0;
        if (d.ages && !errSub) {
            auto evicts = keys.ReinterpretCast<int16_t>();
            FinishSuffixRanks(suffixes, lruSubEvict);
            if (onlyHoles) {
                emptySlots = lruSubEvict;
                ExcludePrefix(suffixes, lruSubEvict, lruSubEvict);
            } else if (prefix >= 0) {
                emptySlots = prefix;
                if (prefix) ExcludePrefix(suffixes, lruSubEvict, prefix);
            } else {
                emptySlots = PackHoles(evicts, occupied.ReinterpretCast<uint32_t>(), lruSubEvict, suffixes);
            }
            older = lruSubEvict - emptySlots - LiveSuffix(suffixes, int32_t(d.probationAge) - 1);
            if (lruSubEvict > 0) {
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(ws.p3EvictG[int64_t(cStart) * p3Chunk], evicts,
                            DataCopyExtParams{1, uint32_t(lruSubEvict * sizeof(int16_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
        }
        auto mBuf = io[0];
        mBuf.SetValue(0, hSub);
        mBuf.SetValue(1, mSub);
        mBuf.SetValue(2, errSub);
        if (d.ages) {
            mBuf.SetValue(3, emptySlots);
            mBuf.SetValue(4, older);
        }
        int32_t metaWords = d.ages ? 5 : 3;
        if (d.ages) {
            for (int32_t a = 0; a < int32_t(d.probationAge); ++a) mBuf.SetValue(metaWords++, LiveSuffix(suffixes, a));
        }
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(ws.metaG[320 + w * 16], mBuf,
                    DataCopyExtParams{1, uint32_t(metaWords * sizeof(int32_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>();
    }

    // Cooperative Step 4 (worker w = sub - 1 in 0..p3W-1): Parallel direct write of each worker's
    // partitioned evict/remaining/hit slices into globalLru. Must run BEFORE CoopEmitRows or
    // CoopUpdateGlobalTags reuses keys[] / values[] when lruInUb is true.
    __aicore__ __attribute__((noinline)) void CoopWriteLruSlice(
        CoopGroupWorkspace &ws,
        int32_t w,
        int32_t p3W,
        int32_t totalLruChunks,
        int32_t remaining,
        bool lruInUb,
        int32_t lruSubHits,
        int32_t lruSubEvict,
        const int32_t *p3EvCnt,
        const int32_t *p3HtCnt)
    {
        int32_t evPrefix = 0, hitPrefix = 0;
        for (int32_t j = 0; j < w; ++j) {
            evPrefix += p3EvCnt[j];
            hitPrefix += p3HtCnt[j];
        }
        GlobalTensor<int16_t> globalLru;
        globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]));
        const int64_t lruRowBase = int64_t(state) * hot;
        if (lruInUb) {
            auto evStage16 = keys[0].ReinterpretCast<int16_t>();
            auto htStage16 = values;
            Sync<HardEvent::S_MTE3>();
            int32_t mPart = 0;
            if (evPrefix < misses && lruSubEvict > 0) {
                mPart = (misses - evPrefix) < lruSubEvict ? (misses - evPrefix) : lruSubEvict;
                WriteAlignedU16(globalLru, lruRowBase + remaining + evPrefix, evStage16, 0, mPart);
            }
            const int32_t rPart = lruSubEvict - mPart;
            if (rPart > 0) {
                const int32_t rDst = (evPrefix + mPart) - misses;
                WriteAlignedU16(globalLru, lruRowBase + rDst, evStage16, mPart, rPart);
            }
            if (lruSubHits > 0) {
                DataCopyPad(globalLru[lruRowBase + remaining + misses + hitPrefix], htStage16[0],
                            DataCopyExtParams{1, uint32_t(lruSubHits * sizeof(int16_t)), 0, 0, 0});
            }
            Sync<HardEvent::MTE3_S>();
        } else {
            const int64_t wsSliceBase = int64_t((w * totalLruChunks) / p3W) * 512;
            auto stg16 = order.ReinterpretCast<int16_t>();
            constexpr int32_t kLruChunk = 4096;
            int32_t mPart = 0;
            if (evPrefix < misses && lruSubEvict > 0) {
                mPart = (misses - evPrefix) < lruSubEvict ? (misses - evPrefix) : lruSubEvict;
                for (int32_t off = 0; off < mPart; off += kLruChunk) {
                    const int32_t n = mPart - off < kLruChunk ? mPart - off : kLruChunk;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(stg16, ws.p3EvictG[wsSliceBase + off], DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_MTE3>();
                    DataCopyPad(globalLru[lruRowBase + remaining + evPrefix + off], stg16,
                                DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0});
                    Sync<HardEvent::MTE3_S>();
                }
            }
            const int32_t rPart = lruSubEvict - mPart;
            if (rPart > 0) {
                const int32_t rDst = (evPrefix + mPart) - misses;
                for (int32_t off = 0; off < rPart; off += kLruChunk) {
                    const int32_t n = rPart - off < kLruChunk ? rPart - off : kLruChunk;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(stg16, ws.p3EvictG[wsSliceBase + mPart + off], DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_MTE3>();
                    DataCopyPad(globalLru[lruRowBase + rDst + off], stg16,
                                DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0});
                    Sync<HardEvent::MTE3_S>();
                }
            }
            for (int32_t off = 0; off < lruSubHits; off += kLruChunk) {
                const int32_t n = lruSubHits - off < kLruChunk ? lruSubHits - off : kLruChunk;
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(stg16, ws.p3HitsG[wsSliceBase + off], DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_MTE3>();
                DataCopyPad(globalLru[lruRowBase + remaining + misses + hitPrefix + off], stg16,
                            DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
        }
    }

    // Cooperative Step 4 (doesSwapLists on sub == 0): Double-buffered 512-wide PIPE_V generation
    // of swapHostG and swapDevG from keys[], ws.orderedG[0..misses), and evictSlots16.
    __aicore__ __attribute__((noinline)) void CoopEmitSwapListsVec(
        CoopGroupWorkspace &ws,
        bool doesEmit,
        const VictimRun *runs, int32_t numRuns)
    {
        if (doesEmit) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(keys, ws.keysG[0],
                        DataCopyExtParams{1, uint32_t(hashSize * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }
        auto evictSlots16 = order.ReinterpretCast<int16_t>();
        if (!doesEmit) {
            CoopLoadEvictSlices(evictSlots16, ws.p3EvictG, runs, numRuns);
        }
        {
            auto *evPadPtr = reinterpret_cast<__ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            const int32_t evPadEnd = (misses + 63) & ~63;
            for (int32_t z = misses; z < evPadEnd; ++z) evPadPtr[z] = 0;
        }
        // Double-buffered 512-wide PIPE_V swapHostG + swapDevG!
        // values[] has >= 4096 int32s (8192 for hashSize=16384), extra[] has >= 4224 int32s.
        auto valAsI32 = values.ReinterpretCast<int32_t>();
        auto blkTile = valAsI32[0];
        PreloadHotBlocks(blkTile);
        LocalTensor<int16_t> mhBufs[2] = {
            valAsI32[512].ReinterpretCast<int16_t>(),
            valAsI32[768].ReinterpretCast<int16_t>()
        };
        LocalTensor<int32_t> swHostBufs[2] = {valAsI32[1024], valAsI32[1536]};
        LocalTensor<int32_t> swDevBufs[2] = {valAsI32[2048], valAsI32[2560]};
        auto tmpA = valAsI32[3072];
        auto tmpB = valAsI32[3584];
        auto tmpF = extra[0].ReinterpretCast<float>();
        Duplicate(mhBufs[0], int16_t(0), 512);
        Duplicate(mhBufs[1], int16_t(0), 512);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();
        Sync<HardEvent::S_MTE2>();

        GlobalTensor<int32_t> swapHostG, swapDevG;
        swapHostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[12]));
        swapDevG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[13]));
        const int64_t swapBase = int64_t(first) * topk;
        const int32_t numSw = (misses + 511) / 512;
        static constexpr event_t kInEv[2] = {EVENT_ID0, EVENT_ID1};
        static constexpr event_t kOutEv[2] = {EVENT_ID2, EVENT_ID3};
        bool outBusy[2] = {false, false};

        const int32_t n0 = misses < 512 ? misses : 512;
        DataCopyPad(mhBufs[0], ws.orderedG[0],
                    DataCopyExtParams{1, uint32_t(n0 * sizeof(int16_t)), 0, 0, 0},
                    DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(kInEv[0]);

        for (int32_t ci = 0; ci < numSw; ++ci) {
            const int32_t cur = ci & 1;
            const int32_t nxt = cur ^ 1;
            const int32_t r = ci * 512;
            const int32_t n = misses - r < 512 ? misses - r : 512;
            const int32_t nVec = (n + 63) & ~63;
            if (ci + 1 < numSw) {
                if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(kInEv[nxt]);
                const int32_t nr = (ci + 1) * 512;
                const int32_t nn = misses - nr < 512 ? misses - nr : 512;
                DataCopyPad(mhBufs[nxt], ws.orderedG[nr],
                            DataCopyExtParams{1, uint32_t(nn * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(kInEv[nxt]);
            }
            WaitFlag<HardEvent::MTE2_V>(kInEv[cur]);
            if (n < nVec) {
                Sync<HardEvent::V_S>();
                auto *mhPad = reinterpret_cast<__ubuf__ int16_t *>(mhBufs[cur].GetPhyAddr());
                for (int32_t z = n; z < nVec; ++z) mhPad[z] = 0;
                Sync<HardEvent::S_V>();
            }
            if (outBusy[cur]) {
                WaitFlag<HardEvent::MTE3_V>(kOutEv[cur]);
                outBusy[cur] = false;
            }
            Cast(tmpF, mhBufs[cur], RoundMode::CAST_NONE, nVec);
            PipeBarrier<PIPE_V>();
            if (ci + 2 < numSw) SetFlag<HardEvent::V_MTE2>(kInEv[cur]);
            Cast(tmpA, tmpF, RoundMode::CAST_RINT, nVec);
            PipeBarrier<PIPE_V>();
            ShiftLeft(tmpA.ReinterpretCast<uint32_t>(), tmpA.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
            PipeBarrier<PIPE_V>();
            Gather(swHostBufs[cur], keys, tmpA.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));

            MapSlotsToDevBlock128Vec(swDevBufs[cur], evictSlots16[r], blkTile, tmpA, tmpB, tmpF, nVec);
            Sync<HardEvent::V_MTE3>();
            DataCopyPad(swapHostG[swapBase + r], swHostBufs[cur],
                        DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
            DataCopyPad(swapDevG[swapBase + r], swDevBufs[cur],
                        DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(kOutEv[cur]);
            outBusy[cur] = true;
        }
        if (outBusy[0]) WaitFlag<HardEvent::MTE3_V>(kOutEv[0]);
        if (outBusy[1]) WaitFlag<HardEvent::MTE3_V>(kOutEv[1]);
        Sync<HardEvent::V_S>();
    }

    // Cooperative Step 4 (doesUpdateTags on tagCore): Independent globalTags update directly from
    // ws.keysG + ws.orderedG + ws.p3EvictG (runs in parallel with sub == 0 swapLists when tagCore == 1).
    __aicore__ __attribute__((noinline)) void CoopUpdateGlobalTags(
        CoopGroupWorkspace &ws,
        GlobalTensor<int32_t> &globalTags,
        int64_t tagRowBase,
        int32_t sub,
        bool doesEmit,
        bool doesSwapLists,
        const VictimRun *runs, int32_t numRuns)
    {
        if (sub != 0 || (doesEmit && !doesSwapLists)) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(keys, ws.keysG[0],
                        DataCopyExtParams{1, uint32_t(hashSize * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }
        constexpr int32_t kTagScatterThreshold = 64;
        const bool canBulkTags = (misses > kTagScatterThreshold) && (hot <= hashSize) &&
                                 (((misses + 63) & ~63) <= orderWords) && (misses <= extraWords * 2);
        if (!canBulkTags) {
            auto evictSlots16 = order.ReinterpretCast<int16_t>();
            if (!doesEmit && !doesSwapLists) {
                CoopLoadEvictSlices(evictSlots16, ws.p3EvictG, runs, numRuns);
            }
            auto valAsI32 = values.ReinterpretCast<int32_t>();
            auto scatterStage = valAsI32[512];
            auto mhChunk16 = valAsI32[1024].ReinterpretCast<int16_t>();
            auto *evPtr = reinterpret_cast<const __ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
            auto *stPtr = reinterpret_cast<__ubuf__ int32_t *>(scatterStage.GetPhyAddr());
            auto *mhPtr = reinterpret_cast<const __ubuf__ int16_t *>(mhChunk16.GetPhyAddr());
            for (int32_t r = 0; r < misses; r += 64) {
                const int32_t n = misses - r < 64 ? misses - r : 64;
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(mhChunk16, ws.orderedG[r],
                            DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                for (int32_t i = 0; i < n; ++i) stPtr[i * 8] = keysPtr[int32_t(mhPtr[i])];
                FlushScatteredTagBatch(globalTags, tagRowBase, scatterStage, evPtr + r, n);
            }
        } else {
            // Bulk UB RMW:
            // 1) Load evictSlots16 into extra[0] (free!)
            // 2) Gather miss host tokens from keys[] into order[0..misses) using PIPE_V!
            // 3) Now keys[] is free -> load globalTags[0..hot) into keys[], 4x scatter, store back!
            auto evictSlots16 = extra[0].ReinterpretCast<int16_t>();
            CoopLoadEvictSlices(evictSlots16, ws.p3EvictG, runs, numRuns);

            auto valAsI32 = values.ReinterpretCast<int32_t>();
            LocalTensor<int16_t> mhBufs[2] = {
                valAsI32[0].ReinterpretCast<int16_t>(),
                valAsI32[256].ReinterpretCast<int16_t>()
            };
            auto tmpA = valAsI32[512];
            auto tmpF = valAsI32[1024].ReinterpretCast<float>();
            Duplicate(mhBufs[0], int16_t(0), 512);
            Duplicate(mhBufs[1], int16_t(0), 512);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_MTE2>();
            Sync<HardEvent::S_MTE2>();
            const int32_t numT = (misses + 511) / 512;
            static constexpr event_t kTgEv[2] = {EVENT_ID4, EVENT_ID5};
            const int32_t tn0 = misses < 512 ? misses : 512;
            DataCopyPad(mhBufs[0], ws.orderedG[0],
                        DataCopyExtParams{1, uint32_t(tn0 * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kTgEv[0]);
            for (int32_t ti = 0; ti < numT; ++ti) {
                const int32_t cur = ti & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t r = ti * 512;
                const int32_t n = misses - r < 512 ? misses - r : 512;
                const int32_t nVec = (n + 63) & ~63;
                if (ti + 1 < numT) {
                    if (ti >= 1) WaitFlag<HardEvent::V_MTE2>(kTgEv[nxt]);
                    const int32_t nr = (ti + 1) * 512;
                    const int32_t nn = misses - nr < 512 ? misses - nr : 512;
                    DataCopyPad(mhBufs[nxt], ws.orderedG[nr],
                                DataCopyExtParams{1, uint32_t(nn * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kTgEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kTgEv[cur]);
                if (n < nVec) {
                    Sync<HardEvent::V_S>();
                    auto *mp = reinterpret_cast<__ubuf__ int16_t *>(mhBufs[cur].GetPhyAddr());
                    for (int32_t z = n; z < nVec; ++z) mp[z] = 0;
                    Sync<HardEvent::S_V>();
                }
                Cast(tmpF, mhBufs[cur], RoundMode::CAST_NONE, nVec);
                PipeBarrier<PIPE_V>();
                if (ti + 2 < numT) SetFlag<HardEvent::V_MTE2>(kTgEv[cur]);
                Cast(tmpA, tmpF, RoundMode::CAST_RINT, nVec);
                PipeBarrier<PIPE_V>();
                ShiftLeft(tmpA.ReinterpretCast<uint32_t>(), tmpA.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
                PipeBarrier<PIPE_V>();
                Gather(order[r], keys, tmpA.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
                PipeBarrier<PIPE_V>();
            }
            Sync<HardEvent::V_S>();
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(keys, globalTags[tagRowBase],
                        DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
            auto *evPtr = reinterpret_cast<const __ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            auto *shPtr = reinterpret_cast<const __ubuf__ int32_t *>(order.GetPhyAddr());
            ScatterTagsInUb4x(keysPtr, evPtr, shPtr, misses);
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(globalTags[tagRowBase], keys,
                        DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        }
    }

    // Rotate [refills][older survivors] inside [0, split). A shard's
    // contiguous input run intersects at most three output segments.
    struct QueueSegment {
        int32_t src, dst, count;
    };

    __aicore__ inline QueueSegment NextQueueSegment(int32_t src, int32_t rank, int32_t count, int32_t split)
    {
        int32_t dst = rank;
        if (rank < misses) {
            dst += split - misses;
            if (count > misses - rank) count = misses - rank;
        } else if (rank < split) {
            dst -= misses;
            if (count > split - rank) count = split - rank;
        }
        return {src, dst, count};
    }

    __aicore__ inline void WriteAgeRun(GlobalTensor<int16_t> &lru, LocalTensor<int16_t> slots,
                                       int32_t src, int32_t rank, int32_t count, int32_t split)
    {
        while (count > 0) {
            const auto seg = NextQueueSegment(src, rank, count, split);
            Sync<HardEvent::S_MTE3>();
            WriteAlignedU16(lru, seg.dst, slots, seg.src, seg.count);
            Sync<HardEvent::MTE3_S>();
            rank += seg.count;
            src += seg.count;
            count -= seg.count;
        }
    }

    // Multi-core cooperative wave orchestrator (k = blockDim / G >= 2 cores per request group).
    // Coordinates 4 chip-wide SyncAll<true>() barriers across:
    //   Step 1A: Parallel 512-tile page translation (TranslateTiles512Vec) + 1-barrier resident fast exit
    //   Step 1B: Leader BuildColdHashTableVec overlapped with worker globalTags chunk-0 prefetch
    //   Step 2 : Parallel hot-tag scan (CoopScanTagsVec)
    //   Step 3 : Leader hit merge & miss extract (CoopMergeAndExtractMisses) || worker LRU partition (CoopPartitionLruWorker)
    //   Step 4 : Parallel direct globalLru write (CoopWriteLruSlice) + CoopEmitRows + swapLists + globalTags
    __aicore__ __attribute__((noinline)) void ProcessCooperative(
        int32_t validRows, int32_t G, int32_t blockDim, int32_t p1Cols)
    {
        const int32_t b = GetBlockIdx();
        const int32_t k = blockDim / G;  // >= 2 guaranteed by caller
        const int32_t myGroup = (b < G * k) ? (b / k) : -1;
        const int32_t sub = (myGroup >= 0) ? (b % k) : -1;
        // Discover (myFirst, myEnd) from io[0..validRows) before Publish(false) reuses io[].
        int32_t myFirst = 0, myEnd = 0;
        if (myGroup >= 0) {
            if (!d.pointers[1]) {
                myFirst = myGroup;
                myEnd = myGroup + 1;
            } else {
                int32_t groups = 0, previous = -1;
                myFirst = -1;
                myEnd = validRows;
                for (int32_t row = 0; row < validRows; ++row) {
                    const int32_t req = io.GetValue(row);
                    if (row == 0 || req != previous) {
                        if (groups == myGroup) myFirst = row;
                        else if (groups == myGroup + 1) {
                            myEnd = row;
                            break;
                        }
                        ++groups;
                    }
                    previous = req;
                }
            }
        }

        // Clear any graph-padding rows [validRows..rows) across all cores.
        for (int32_t r = validRows + b; r < rows; r += blockDim) {
            ResetGroupState();
            first = r;
            end = r + 1;
            Publish(false);
        }

        // Compute per-group GM workspace pointers (64-byte aligned, identical to tiling.cpp).
        const uint64_t wsKeysBytes = (uint64_t(hashSize) * sizeof(int32_t) + 63ULL) & ~63ULL;
        const uint64_t wsValuesBytes = (uint64_t(hashSize) * sizeof(int16_t) + 63ULL) & ~63ULL;
        const uint64_t wsOrderedBytes = (uint64_t(hashSize) * sizeof(int16_t) + 63ULL) & ~63ULL;
        const uint64_t wsBitmapBytes = ((((uint64_t(hot) + 255ULL) / 256ULL) * 32ULL) + 63ULL) & ~63ULL;
        const uint64_t wsP2HitsBytes = (uint64_t(hot) * sizeof(int32_t) + 63ULL) & ~63ULL;
        const uint64_t wsP3EvictBytes = (uint64_t(hot) * sizeof(int16_t) + 63ULL) & ~63ULL;
        const uint64_t wsP3HitsBytes = (uint64_t(hot) * sizeof(int16_t) + 63ULL) & ~63ULL;
        const uint64_t wsBase = myGroup >= 0 ? (d.pointers[19] + uint64_t(myGroup) * d.geometry[26]) : 0ULL;

        CoopGroupWorkspace ws;
        if (myGroup >= 0) {
            uint64_t off = wsBase;
            ws.keysG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(off)); off += wsKeysBytes;
            ws.valuesG.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(off)); off += wsValuesBytes;
            ws.orderedG.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(off)); off += wsOrderedBytes;
            ws.bitmapG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(off)); off += wsBitmapBytes;
            ws.p2HitsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(off)); off += wsP2HitsBytes;
            ws.p3EvictG.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(off)); off += wsP3EvictBytes;
            // RPLRU requires hashSize >= hot, so the hit list never spills.
            // Overlay the unused p3HitsG region with the occupied-slot bitmap.
            ws.occupiedG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(off));
            ws.p3HitsG.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(off)); off += wsP3HitsBytes;
            ws.metaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(off));
        }

        bool groupActive = false;
        if (myGroup >= 0) {
            ResetGroupState();
            first = myFirst;
            end = myEnd;
            const bool valid = BindRow(first, validRows);
            const bool inBounds = valid && request >= 0 && request < int32_t(d.geometry[7]) &&
                                  state >= 0 && state < int32_t(d.geometry[11]);
            if (!inBounds) {
                if (sub == 0) {
                    error = -1;
                    Publish(!valid ? false : true);
                    auto mBuf = io[0];
                    mBuf.SetValue(0, int32_t(1));  // GROUP_DONE
                    for (int32_t j = 1; j < 8; ++j) mBuf.SetValue(j, int32_t(0));
                    Sync<HardEvent::S_MTE3>();
                    DataCopyPad(ws.metaG[0], mBuf, DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                    Sync<HardEvent::MTE3_S>();
                }
            } else {
                groupActive = true;
            }
        }

        // STEP 1A: Parallel 512-tile translation across all k cores.
        const bool canWaveCold = (blockDim * 8 <= hot) && (blockDim * 8 <= orderWords);
        GlobalTensor<int32_t> wsWaveColdG;
        wsWaveColdG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            d.pointers[19] + wsKeysBytes + wsValuesBytes + wsOrderedBytes + wsBitmapBytes));
        int32_t coldCntSub = 0;
        if (groupActive) {
            const int32_t totalTiles = (end - first) * ((topk + 511) / 512);
            const int32_t tStart = (sub * totalTiles) / k;
            const int32_t tEnd = ((sub + 1) * totalTiles) / k;
            coldCntSub = TranslateTiles512Vec(tStart, tEnd, p1Cols);
        }
        if (canWaveCold) {
            auto mBuf = io[0];
            mBuf.SetValue(0, groupActive ? coldCntSub : int32_t(0));
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(wsWaveColdG[b * 8], mBuf, DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        } else if (groupActive) {
            auto mBuf = io[0];
            mBuf.SetValue(0, coldCntSub);
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(ws.metaG[64 + sub * 16], mBuf, DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        }

        // ==================== BARRIER 1 ====================
        SyncAll<true>();

        int32_t myGroupCold = 0;
        if (canWaveCold) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(order[0], wsWaveColdG[0], DataCopyExtParams{1, uint32_t(blockDim * 8 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            int32_t totalWaveCold = 0;
            for (int32_t g = 0; g < G; ++g) {
                int32_t gCold = 0;
                const int32_t bStart = g * k;
                for (int32_t s = 0; s < k; ++s) {
                    gCold += order.GetValue((bStart + s) * 8);
                }
                totalWaveCold += gCold;
                if (g == myGroup) myGroupCold = gCold;
            }
            if (totalWaveCold == 0) {
                if (groupActive) {
                    if (d.ages && sub == 0) DeferAgeIncrement();
                    auto dummyEv = order.ReinterpretCast<int16_t>();
                    CoopEmitRows(first + sub, k, first, end, 0, 0, true, dummyEv);
                }
                return;
            }
        }

        // STEP 1B: Leader (sub == 0) builds cold hash table; workers (sub > 0) prefetch globalTags chunk 0.
        const int32_t totalTagChunks = hot / 512;
        const int32_t s2MaxK = totalTagChunks > kMaxTagWorkers ? kMaxTagWorkers : totalTagChunks;
        const int32_t s2K = k < s2MaxK ? k : s2MaxK;
        const int32_t s2Q = s2K > 0 ? (totalTagChunks / s2K) : 0;
        const int32_t s2Rem = s2K > 0 ? (totalTagChunks % s2K) : 0;
        const int32_t numMyChunks = (groupActive && sub >= 0 && sub < s2K) ? (s2Q + (sub < s2Rem ? 1 : 0)) : 0;
        const int32_t myChunkOffset = (groupActive && sub >= 0 && sub < s2K)
            ? (sub < s2Rem ? sub * (s2Q + 1) : s2Rem * (s2Q + 1) + (sub - s2Rem) * s2Q) : 0;
        bool workerPrefetchedTag0 = false;
        GlobalTensor<int32_t> globalTags;
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[6]));
        const int64_t tagRowBase = groupActive ? (int64_t(state) * hot) : 0;

        if (groupActive && sub == 0) {
            if (canWaveCold) {
                references = myGroupCold;
            } else {
                DataCopyPad(order[0], ws.metaG[64], DataCopyExtParams{1, uint32_t(k * 16 * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                int32_t totalColdRefs = 0;
                for (int32_t s = 0; s < k; ++s) {
                    totalColdRefs += order.GetValue(s * 16);
                }
                references = totalColdRefs;
            }
            if (references == 0) {
                auto mBuf = io[0];
                mBuf.SetValue(0, int32_t(2));  // FAST_ALL_RESIDENT
                for (int32_t j = 1; j < 8; ++j) mBuf.SetValue(j, int32_t(0));
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(ws.metaG[0], mBuf, DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            } else {
                BuildColdHashTableVec();
                if (!error && uniqueCold > hot) {
                    error = uniqueCold;
                }
                auto mBuf = io[0];
                mBuf.SetValue(0, error ? int32_t(-1) : int32_t(0));
                mBuf.SetValue(1, references);
                mBuf.SetValue(2, uniqueCold);
                mBuf.SetValue(3, int32_t(0));
                mBuf.SetValue(4, int32_t(0));
                mBuf.SetValue(5, int32_t(1));
                mBuf.SetValue(6, error);
                mBuf.SetValue(7, int32_t(0));
                Sync<HardEvent::S_MTE3>();
                if (!error) {
                    DataCopyPad(ws.keysG[0], keys,
                                DataCopyExtParams{1, uint32_t(hashSize * sizeof(int32_t)), 0, 0, 0});
                    if (uniqueCold > 0) {
                        DataCopyPad(ws.orderedG[0], values,
                                    DataCopyExtParams{1, uint32_t(uniqueCold * sizeof(int16_t)), 0, 0, 0});
                    }
                }
                DataCopyPad(ws.metaG[0], mBuf, DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
        } else if (groupActive && sub > 0 && numMyChunks > 0) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(order[0], globalTags[tagRowBase + int64_t(myChunkOffset) * 512],
                        DataCopyExtParams{1, uint32_t(512 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            workerPrefetchedTag0 = true;
        }

        // ==================== BARRIER 2 ====================
        SyncAll<true>();

        // STEP 2: Parallel contiguous-chunk hot-tag scan.
        int32_t groupState = 1;
        if (groupActive) {
            DataCopyPad(io, ws.metaG[0], DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            groupState = io.GetValue(0);
            references = io.GetValue(1);
            uniqueCold = io.GetValue(2);
            error = io.GetValue(6);
        }
        if (groupActive && groupState == 0) {
            CoopScanTagsVec(ws, globalTags, tagRowBase, sub, s2K, myChunkOffset, numMyChunks, workerPrefetchedTag0);
        }

        // ==================== BARRIER 3 ====================
        SyncAll<true>();

        // STEP 3: Leader merges tag hits & extracts misses; workers (1..p3W) partition LRU in parallel.
        const int32_t totalLruChunks = hot / 512;
        const int32_t available = k - 1 < kMaxPartitionWorkers ? k - 1 : kMaxPartitionWorkers;
        const int32_t p3W = d.ages && totalLruChunks < available ? totalLruChunks : available;
        int32_t emptySlots = 0, ageSteps = 0;
        bool lruInUb = false;
        int32_t lruSubHits = 0, lruSubEvict = 0;
        if (groupActive && groupState == 0) {
            if (sub == 0) {
                CoopMergeAndExtractMisses(ws, s2K, s2Q, s2Rem);
            } else if (sub >= 1 && sub <= p3W) {
                CoopPartitionLruWorker(ws, sub - 1, p3W, totalLruChunks, s2K, lruInUb,
                                       lruSubHits, lruSubEvict, emptySlots, ageSteps);
            }
        }

        // ==================== BARRIER 4 (FINAL BARRIER) ====================
        SyncAll<true>();

        // STEP 4: Parallel direct globalLru write + CoopEmitRows + swapLists + globalTags update.
        if (!groupActive || groupState == 1) return;
        if (groupState == -1) {
            if (sub == 0) {
                if (!error) error = -1;
                Publish(true);
            }
            return;
        }
        if (groupState == 2) {
            if (d.ages && sub == 0) DeferAgeIncrement();
            auto dummyEv = order.ReinterpretCast<int16_t>();
            CoopEmitRows(first + sub, k, first, end, 0, 0, true, dummyEv);
            return;
        }

        DataCopyPad(io[0], ws.metaG[0], DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(io[16], ws.metaG[320], DataCopyExtParams{1, uint32_t(p3W * 16 * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        const int32_t totalHits = io.GetValue(4);
        misses = io.GetValue(5);
        int32_t sumHits = 0, sumEvict = 0, sumErr = 0;
        int32_t p3EvCnt[8], p3HtCnt[8];
        VictimRun runs[2 * kMaxPartitionWorkers];
        int32_t numRuns = 0, totalEmpty = 0, totalOlder = 0;
        int32_t prefixEmpty = 0, prefixEvict = 0, prefixHit = 0;
        for (int32_t w = 0; w < p3W; ++w) {
            const int32_t hW = io.GetValue(16 + w * 16 + 0);
            const int32_t eW = io.GetValue(16 + w * 16 + 1);
            const int32_t rW = io.GetValue(16 + w * 16 + 2);
            p3HtCnt[w] = hW;
            p3EvCnt[w] = eW;
            sumHits += hW;
            sumEvict += eW;
            sumErr += rW;
            const int32_t base = ((w * totalLruChunks) / p3W) * 512;
            if (d.ages) {
                const int32_t holes = io.GetValue(16 + w * 16 + 3);
                totalEmpty += holes;
                totalOlder += io.GetValue(16 + w * 16 + 4);
                if (w < sub - 1) {
                    prefixEmpty += holes;
                    prefixEvict += eW;
                    prefixHit += hW;
                }
                if (holes) runs[numRuns++] = {base, holes};
            } else if (eW) {
                runs[numRuns++] = {base, eW};
            }
        }
        const bool lruCorrupt = (sumErr != 0 || sumHits != totalHits || sumEvict != hot - totalHits);
        const bool unionOverflow = (int64_t(totalHits) + int64_t(misses) > int64_t(d.geometry[21]) ||
                                    totalHits + misses > hot);
        if (lruCorrupt || unionOverflow) {
            if (sub == 0) {
                error = lruCorrupt ? -1 : (totalHits + misses);
                Publish(true);
            }
            return;
        }

        const int32_t remaining = hot - totalHits - misses;
        const int32_t groupRows = end - first;
        if (d.ages) {
            // The global victim sequence is all empty slices then all occupied
            // slices, each stable in original LRU order. Every consumer reads
            // the same runs from the existing partition workspace.
            for (int32_t w = 0; w < p3W; ++w) {
                const int32_t holes = io.GetValue(16 + w * 16 + 3);
                const int32_t occupied = p3EvCnt[w] - holes;
                if (occupied) runs[numRuns++] = {((w * totalLruChunks) / p3W) * 512 + holes, occupied};
            }
            if (sub >= 1 && sub <= p3W) {
                const int32_t w = sub - 1;
                auto evicts = keys.ReinterpretCast<int16_t>();
                GlobalTensor<int16_t> lru;
                lru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]) + int64_t(state) * hot);
                const int32_t boundary = totalEmpty + totalOlder;
                const int32_t split = misses > boundary ? misses : boundary;
                const int32_t liveRank = totalEmpty + prefixEvict - prefixEmpty;
                const int32_t hitRank = sumEvict + prefixHit;
                WriteAgeRun(lru, evicts, 0, prefixEmpty, emptySlots, split);
                WriteAgeRun(lru, evicts, emptySlots, liveRank,
                            lruSubEvict - emptySlots, split);
                Sync<HardEvent::S_MTE3>();
                WriteAlignedU16(lru, hitRank, values, 0, lruSubHits);
                Sync<HardEvent::MTE3_S>();
                if (w == 0) SaveSuffixes(totalHits, p3W, nullptr);
                if (w == 0 && ageSteps > 1) {
                    Scalar(d.pendingAge, int64_t(state) * vllm_ascend::hisparse::kPendingAgeStride, 0);
                }
            }
        } else if (sub >= 1 && sub <= p3W) {
            CoopWriteLruSlice(ws, sub - 1, p3W, totalLruChunks, remaining,
                              lruInUb, lruSubHits, lruSubEvict, p3EvCnt, p3HtCnt);
        }

        const bool hasSwap = (misses > 0);
        const bool doesSwapLists = (sub == 0 && hasSwap);
        const int32_t tagCore = (k >= 2 && misses >= 1536) ? 1 : 0;
        const bool doesUpdateTags = (sub == tagCore && hasSwap);

        bool doesEmit = false;
        int32_t myEmitStart = end, myEmitStep = k;
        if (hasSwap && tagCore == 1 && k >= groupRows + 2) {
            if (sub >= 2 && sub < 2 + groupRows) {
                doesEmit = true;
                myEmitStart = first + (sub - 2);
                myEmitStep = groupRows;
            }
        } else if (k >= groupRows + 1 + p3W) {
            if (sub >= 1 + p3W && sub < 1 + p3W + groupRows) {
                doesEmit = true;
                myEmitStart = first + (sub - (1 + p3W));
                myEmitStep = groupRows;
            }
        } else if (k > groupRows && hasSwap) {
            if (sub >= 1 && sub <= groupRows) {
                doesEmit = true;
                myEmitStart = first + (sub - 1);
                myEmitStep = groupRows;
            }
        } else {
            const int32_t emitSlot = hasSwap ? (k - 1 - sub) : sub;
            if (emitSlot < groupRows) {
                doesEmit = true;
                myEmitStart = first + emitSlot;
                myEmitStep = k;
            }
        }

        if (doesEmit) {
            if (sub > 0) {
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(values, ws.valuesG[0],
                            DataCopyExtParams{1, uint32_t(hashSize * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
            }
            auto evictSlots16 = order.ReinterpretCast<int16_t>();
            CoopLoadEvictSlices(evictSlots16, ws.p3EvictG, runs, numRuns);
            CoopEmitRows(myEmitStart, myEmitStep, first, end, references, misses, false, evictSlots16);
        }
        if (doesSwapLists) {
            CoopEmitSwapListsVec(ws, doesEmit, runs, numRuns);
        }
        if (doesUpdateTags) {
            CoopUpdateGlobalTags(ws, globalTags, tagRowBase, sub, doesEmit, doesSwapLists,
                                 runs, numRuns);
        }
    }

    template <typename Index>
    __aicore__ inline void AssignMissRanks(__ubuf__ int16_t *valuesPtr, const __ubuf__ Index *hfPtr,
                                           int32_t n, int32_t &mFound)
    {
        int32_t mf = mFound;
        int32_t i = 0;
        for (; i + 3 < n; i += 4) {
            valuesPtr[int32_t(hfPtr[i])]     = int16_t(-(mf + 2));
            valuesPtr[int32_t(hfPtr[i + 1])] = int16_t(-(mf + 3));
            valuesPtr[int32_t(hfPtr[i + 2])] = int16_t(-(mf + 4));
            valuesPtr[int32_t(hfPtr[i + 3])] = int16_t(-(mf + 5));
            mf += 4;
        }
        for (; i < n; ++i) {
            valuesPtr[int32_t(hfPtr[i])] = int16_t(-(mf + 2));
            ++mf;
        }
        mFound = mf;
    }

    // 100% vectorized, zero-SyncAll, zero-GM-workspace single-core-per-group fast path
    // used by ProcessCoopEntry() when concurrency saturates the chip (G * kMinCoopCores > blockDim).
    // Shares TranslateBlock128TileVec, ComputeHashVec, VecHash2ProbeCold, BatchInsertOrdered*,
    // VecHash2ProbeTags, PartitionLru512Vec, and CoopEmitRows(first, 1, ...) with multi-core!
    __aicore__ __attribute__((noinline)) void ProcessSingleGroupVec(int32_t p1Cols)
    {
        const int32_t groupRows = end - first;
        const int32_t hSize = hashSize;
        const int64_t tagRowBase = int64_t(state) * hot;
        const int64_t lruRowBase = int64_t(state) * hot;
        const int64_t swapBase = int64_t(first) * topk;

        GlobalTensor<int32_t> globalTags, swapHostG, swapDevG;
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[6]));
        swapHostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[12]));
        swapDevG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[13]));
        GlobalTensor<int16_t> globalLru;
        globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]));

        // PHASE 1A: Shared 512-wide double-buffered page-table translation
        references = TranslateTiles512Vec(0, groupRows * ((topk + 511) / 512), p1Cols);
        Sync<HardEvent::MTE3_MTE2>();
        if (references == 0) {
            if (d.ages) DeferAgeIncrement();
            auto dummyEv = order.ReinterpretCast<int16_t>();
            CoopEmitRows(first, 1, first, end, 0, 0, true, dummyEv);
            return;
        }

        // PHASE 1B: Shared 1024/512-wide double-buffered cold-token union -> keys[] + ordered in values[]
        BuildColdHashTableVec();
        Sync<HardEvent::MTE3_MTE2>();
        if (error || uniqueCold > hot) {
            if (!error) error = uniqueCold;
            Publish(true);
            return;
        }
        // Preserve ordered[0..uniqueCold) in extra[0] while Phase 2 writes hit slots into values[].
        auto orderedSave16 = extra[0].ReinterpretCast<int16_t>();
        CopyInt16Fast(reinterpret_cast<__ubuf__ int16_t *>(orderedSave16.GetPhyAddr()),
                      reinterpret_cast<const __ubuf__ int16_t *>(values.GetPhyAddr()), uniqueCold);

        // =====================================================================
        // PHASE 2: 512-wide double-buffered VecHash2ProbeTags in order[0..7776)
        //          + hitBitmap at order[7808] + miss rank + swapHostG writeback
        // =====================================================================
        constexpr int32_t kHitBmOff = 7808;  // 7808 + 512 = 8320 <= 9216 <= orderWords
        const int32_t hitBitmapWords = (hot + 255) / 256 * 8;
        auto hitBitmap = order[kHitBmOff].ReinterpretCast<uint32_t>();
        // RPLRU reserves max(9216, hot) words. Both bitmaps fit after word 7808.
        auto occupied16 = order[kHitBmOff + hitBitmapWords].ReinterpretCast<uint16_t>();
        int32_t totalHits = 0;
        int32_t holeCount = 0;
        bool needHoles = false;
        {
            Duplicate(values, int16_t(-1), hSize);
            for (int32_t w = 0; w < hitBitmapWords; ++w) hitBitmap.SetValue(w, uint32_t(0));
            constexpr int32_t p2Chunk = 512;
            constexpr int32_t p2MaskWords = (p2Chunk / 16) / 2;
            LocalTensor<int32_t> tagBufs[2] = {order[0 * p2Chunk], order[1 * p2Chunk]};
            auto tSafe = order[2 * p2Chunk];
            auto tA = order[3 * p2Chunk];
            auto tB = order[4 * p2Chunk];
            auto tH0 = order[5 * p2Chunk];
            auto tK0 = order[6 * p2Chunk];
            auto tH1 = order[7 * p2Chunk];
            auto tTmp1 = order[8 * p2Chunk];
            auto tTmp2 = order[9 * p2Chunk];
            auto floats = order[10 * p2Chunk].ReinterpretCast<float>();
            auto idxTile = order[11 * p2Chunk];
            auto fSafe = order[12 * p2Chunk].ReinterpretCast<float>();
            auto tZeros = order[13 * p2Chunk];
            auto collOutBuf = order[14 * p2Chunk];
            const int32_t mOff = 15 * p2Chunk;
            auto vPosMask = order[mOff + 0 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vExact0 = order[mOff + 1 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vColl0 = order[mOff + 2 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vExact1 = order[mOff + 3 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vColl1 = order[mOff + 4 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vTmpMask = order[mOff + 5 * p2MaskWords].ReinterpretCast<uint8_t>();

            CreateVecIndex(idxTile, int32_t(0), uint32_t(p2Chunk));
            Duplicate(tZeros, int32_t(0), p2Chunk);
            PipeBarrier<PIPE_V>();
            GatherMaskParams gParams;
            gParams.repeatTimes = 1;
            gParams.src0BlockStride = 1;
            gParams.src0RepeatStride = 8;
            gParams.src1RepeatStride = 8;

            const int32_t tagChunks = hot / p2Chunk;
            auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
            auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
            auto *bmPtr = reinterpret_cast<__ubuf__ uint32_t *>(hitBitmap.GetPhyAddr());
            static constexpr event_t kPingEv[2] = {EVENT_ID4, EVENT_ID5};

            Sync<HardEvent::S_MTE2>();
            Sync<HardEvent::V_MTE2>();
            // Scan chunks in REVERSE slot order (tagChunks-1 down to 0) and hits in reverse order
            // within each chunk: smaller slots always overwrite larger slots -> 100% branchless
            // valuesPtr[h] writes (zero read-compare-branch!) AND direct 16-word vExact0 bitmap copy!
            DataCopyPad(tagBufs[0], globalTags[tagRowBase + int64_t(tagChunks - 1) * p2Chunk],
                        DataCopyExtParams{1, uint32_t(p2Chunk * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kPingEv[0]);
            const int32_t mask = int32_t(hashMask);
            const bool pow2 = isPow2Hash;
            for (int32_t ci = 0; ci < tagChunks; ++ci) {
                const int32_t cur = ci & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t c = tagChunks - 1 - ci;
                const int32_t base = c * p2Chunk;
                if (ci + 1 < tagChunks) {
                    if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(kPingEv[nxt]);
                    DataCopyPad(tagBufs[nxt], globalTags[tagRowBase + int64_t(c - 1) * p2Chunk],
                                DataCopyExtParams{1, uint32_t(p2Chunk * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kPingEv[cur]);
                auto curTags = tagBufs[cur];
                Cast(floats, curTags, RoundMode::CAST_NONE, p2Chunk);
                Max(tSafe, curTags, tZeros, p2Chunk);
                PipeBarrier<PIPE_V>();
                if (ci + 2 < tagChunks) SetFlag<HardEvent::V_MTE2>(kPingEv[cur]);
                CompareScalar(vPosMask, floats, 0.0f, CMPMODE::GE, p2Chunk);
                PipeBarrier<PIPE_V>();

                const uint64_t coll1Cnt = VecHash2ProbeTags(
                    tSafe, tA, tB, tH0, tK0, tH1, tTmp1, collOutBuf, floats, fSafe, tZeros,
                    vPosMask, vExact0, vColl0, vExact1, vColl1, vTmpMask, gParams, p2Chunk);

                if (d.ages) {
                    auto bits = vPosMask.ReinterpretCast<uint16_t>();
                    Or(occupied16[c * 32], bits, bits, 32);
                    uint64_t live = 0;
                    GatherMask(tK0, idxTile, vPosMask.ReinterpretCast<uint32_t>(),
                               true, uint32_t(p2Chunk), gParams, live);
                    holeCount += p2Chunk - int32_t(live);
                    needHoles = holeCount != 0;
                }
                uint64_t exactCnt = 0;
                GatherMask(tTmp1, tH0, vExact0.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, exactCnt);
                if (exactCnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tTmp2, idxTile, vExact0.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, posCnt);
                }
                if (coll1Cnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tA, idxTile, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, posCnt);
                    GatherMask(tB, tH1, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, posCnt);
                }
                PipeBarrier<PIPE_V>();
                if (exactCnt > 0 || coll1Cnt > 0) {
                    Sync<HardEvent::V_S>();
                    __ubuf__ uint32_t *bmChunk = bmPtr + c * 16;
                    if (exactCnt > 0) {
                        auto *vExPtr = reinterpret_cast<const __ubuf__ uint32_t *>(vExact0.GetPhyAddr());
                        bmChunk[0]  = vExPtr[0];  bmChunk[1]  = vExPtr[1];
                        bmChunk[2]  = vExPtr[2];  bmChunk[3]  = vExPtr[3];
                        bmChunk[4]  = vExPtr[4];  bmChunk[5]  = vExPtr[5];
                        bmChunk[6]  = vExPtr[6];  bmChunk[7]  = vExPtr[7];
                        bmChunk[8]  = vExPtr[8];  bmChunk[9]  = vExPtr[9];
                        bmChunk[10] = vExPtr[10]; bmChunk[11] = vExPtr[11];
                        bmChunk[12] = vExPtr[12]; bmChunk[13] = vExPtr[13];
                        bmChunk[14] = vExPtr[14]; bmChunk[15] = vExPtr[15];
                        auto *hPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp1.GetPhyAddr());
                        auto *pPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp2.GetPhyAddr());
                        const int32_t eN = int32_t(exactCnt);
                        totalHits += eN;
                        int32_t i = eN - 1;
                        for (; i >= 3; i -= 4) {
                            valuesPtr[hPtr[i]]     = int16_t(base + pPtr[i]);
                            valuesPtr[hPtr[i - 1]] = int16_t(base + pPtr[i - 1]);
                            valuesPtr[hPtr[i - 2]] = int16_t(base + pPtr[i - 2]);
                            valuesPtr[hPtr[i - 3]] = int16_t(base + pPtr[i - 3]);
                        }
                        for (; i >= 0; --i) {
                            valuesPtr[hPtr[i]] = int16_t(base + pPtr[i]);
                        }
                    }
                    if (coll1Cnt > 0) {
                        auto *cHostPtr = reinterpret_cast<const __ubuf__ int32_t *>(collOutBuf.GetPhyAddr());
                        auto *cPosPtr = reinterpret_cast<const __ubuf__ int32_t *>(tA.GetPhyAddr());
                        auto *cH1Ptr = reinterpret_cast<const __ubuf__ int32_t *>(tB.GetPhyAddr());
                        const int32_t cN = int32_t(coll1Cnt);
                        if (pow2) {
                            for (int32_t i = cN - 1; i >= 0; --i) {
                                const int32_t host = cHostPtr[i];
                                int32_t h = (cH1Ptr[i] + 1) & mask;
                                int32_t found = -1;
                                for (int32_t probe = 0; probe < hSize; ++probe) {
                                    const int32_t key = keysPtr[h];
                                    if (key == host) { found = h; break; }
                                    if (key == -1) break;
                                    h = (h + 1) & mask;
                                }
                                if (found >= 0) {
                                    const int32_t local = cPosPtr[i];
                                    bmChunk[local >> 5] |= (uint32_t(1) << (local & 31));
                                    ++totalHits;
                                    valuesPtr[found] = int16_t(base + local);
                                }
                            }
                        } else {
                            for (int32_t i = cN - 1; i >= 0; --i) {
                                int32_t hStart = cH1Ptr[i] + 1;
                                if (hStart == hSize) hStart = 0;
                                const int32_t found = LookupFindAt(cHostPtr[i], hStart, keysPtr, hSize);
                                if (found >= 0) {
                                    const int32_t local = cPosPtr[i];
                                    bmChunk[local >> 5] |= (uint32_t(1) << (local & 31));
                                    ++totalHits;
                                    valuesPtr[found] = int16_t(base + local);
                                }
                            }
                        }
                    }
                    Sync<HardEvent::S_V>();
                }
            }
            Sync<HardEvent::V_S>();
        }

        // Vectorized 512-wide PIPE_V miss extraction + PIPE_V Gather(keys) + double-buffered swapHostG!
        // order[0..7808) is 100% free (hitBitmap sits at order[7808]).
        {
            auto *ordPtr = reinterpret_cast<const __ubuf__ int16_t *>(orderedSave16.GetPhyAddr());
            auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
            auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
            int32_t mFound = 0;
            if (totalHits == 0) {
                // 100% miss fast path: every orderedSave16 entry is a miss!
                {
                    auto *op = reinterpret_cast<__ubuf__ int16_t *>(orderedSave16.GetPhyAddr());
                    const int32_t padEnd = (uniqueCold + 63) & ~63;
                    for (int32_t z = uniqueCold; z < padEnd; ++z) op[z] = 0;
                }
                auto h32 = order[0];
                auto hOff = order[512];
                auto vF = order[1024].ReinterpretCast<float>();
                LocalTensor<int32_t> swBufs[2] = {order[1536], order[2048]};
                static constexpr event_t kSwEv[2] = {EVENT_ID2, EVENT_ID3};
                bool swBusy[2] = {false, false};
                Sync<HardEvent::S_V>();
                for (int32_t off = 0, bi = 0; off < uniqueCold; off += 512, ++bi) {
                    const int32_t n = uniqueCold - off < 512 ? uniqueCold - off : 512;
                    const int32_t nVec = (n + 63) & ~63;
                    const int32_t cur = bi & 1;
                    if (swBusy[cur]) {
                        WaitFlag<HardEvent::MTE3_V>(kSwEv[cur]);
                        swBusy[cur] = false;
                    }
                    Cast(vF, orderedSave16[off], RoundMode::CAST_NONE, nVec);
                    PipeBarrier<PIPE_V>();
                    Cast(h32, vF, RoundMode::CAST_RINT, nVec);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(hOff.ReinterpretCast<uint32_t>(), h32.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
                    PipeBarrier<PIPE_V>();
                    Gather(swBufs[cur], keys, hOff.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_MTE3>();
                    DataCopyPad(swapHostG[swapBase + off], swBufs[cur],
                                DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
                    SetFlag<HardEvent::MTE3_V>(kSwEv[cur]);
                    swBusy[cur] = true;
                }
                int32_t i = 0;
                for (; i + 3 < uniqueCold; i += 4) {
                    valuesPtr[int32_t(ordPtr[i])]     = int16_t(-(i + 2));
                    valuesPtr[int32_t(ordPtr[i + 1])] = int16_t(-(i + 3));
                    valuesPtr[int32_t(ordPtr[i + 2])] = int16_t(-(i + 4));
                    valuesPtr[int32_t(ordPtr[i + 3])] = int16_t(-(i + 5));
                }
                for (; i < uniqueCold; ++i) valuesPtr[int32_t(ordPtr[i])] = int16_t(-(i + 2));
                if (swBusy[0]) WaitFlag<HardEvent::MTE3_V>(kSwEv[0]);
                if (swBusy[1]) WaitFlag<HardEvent::MTE3_V>(kSwEv[1]);
                Sync<HardEvent::V_S>();
                mFound = uniqueCold;
            } else {
                auto h32 = order[0];
                auto hOff = order[512];
                auto vGathered = order[1024].ReinterpretCast<int16_t>();
                auto vF = order[1536].ReinterpretCast<float>();
                auto hFiltered = order[2048].ReinterpretCast<uint16_t>();
                auto hMiss32 = order[2560];
                auto vNegMask = order[3072].ReinterpretCast<uint8_t>();
                LocalTensor<int32_t> swBufs[2] = {order[3584], order[4096]};
                GatherMaskParams gm16, gm32;
                gm16.repeatTimes = 1; gm16.src0BlockStride = 1; gm16.src0RepeatStride = 8; gm16.src1RepeatStride = 8;
                gm32.repeatTimes = 1; gm32.src0BlockStride = 1; gm32.src0RepeatStride = 8; gm32.src1RepeatStride = 8;
                static constexpr event_t kSwEv[2] = {EVENT_ID2, EVENT_ID3};
                bool swBusy[2] = {false, false};
                int32_t swToggle = 0;
                const int32_t vecU = (uniqueCold / 512) * 512;
                Sync<HardEvent::S_V>();
                // Keep padded lanes safe for the rounded Gather. Every
                // subsequent compacted index is also a valid offset into keys.
                if (d.ages) {
                    Duplicate(hMiss32, int32_t(0), 512);
                    PipeBarrier<PIPE_V>();
                }
                for (int32_t off = 0; off < vecU; off += 512) {
                    uint64_t count = 0;
                    if (d.ages) {
                        BuildMissMask512Vec(h32, vNegMask, orderedSave16[off], hOff, vGathered, vF);
                        GatherMask(hMiss32, h32, vNegMask.ReinterpretCast<uint32_t>(), true, uint32_t(512), gm32, count);
                        PipeBarrier<PIPE_V>();
                    } else {
                        count = FilterMissSlots512Vec(
                            hFiltered, h32, vNegMask, orderedSave16[off], hOff, vGathered, vF, gm16);
                    }
                    if (count > 0) {
                        const int32_t n = int32_t(count);
                        const int32_t nVec = (n + 63) & ~63;
                        const int32_t cur = swToggle & 1;
                        ++swToggle;
                        if (!d.ages) {
                            uint64_t cnt32 = 0;
                            Duplicate(hMiss32, int32_t(0), nVec);
                            PipeBarrier<PIPE_V>();
                            GatherMask(hMiss32, h32, vNegMask.ReinterpretCast<uint32_t>(),
                                       true, uint32_t(512), gm32, cnt32);
                            PipeBarrier<PIPE_V>();
                        }
                        ShiftLeft(hOff.ReinterpretCast<uint32_t>(), hMiss32.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
                        PipeBarrier<PIPE_V>();
                        if (swBusy[cur]) {
                            WaitFlag<HardEvent::MTE3_V>(kSwEv[cur]);
                            swBusy[cur] = false;
                        }
                        Gather(swBufs[cur], keys, hOff.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_MTE3>();
                        DataCopyPad(swapHostG[swapBase + mFound], swBufs[cur],
                                    DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
                        SetFlag<HardEvent::MTE3_V>(kSwEv[cur]);
                        swBusy[cur] = true;

                        Sync<HardEvent::V_S>();
                        if (d.ages) {
                            AssignMissRanks(valuesPtr, reinterpret_cast<const __ubuf__ int32_t *>(hMiss32.GetPhyAddr()),
                                            n, mFound);
                        } else {
                            AssignMissRanks(valuesPtr, reinterpret_cast<const __ubuf__ int16_t *>(hFiltered.GetPhyAddr()),
                                            n, mFound);
                        }
                        Sync<HardEvent::S_V>();
                    }
                }
                if (swBusy[0]) WaitFlag<HardEvent::MTE3_V>(kSwEv[0]);
                if (swBusy[1]) WaitFlag<HardEvent::MTE3_V>(kSwEv[1]);
                Sync<HardEvent::V_S>();
                // Tail [vecU..uniqueCold)
                if (vecU < uniqueCold) {
                    auto swTail = swBufs[0];
                    auto *swPtr = reinterpret_cast<__ubuf__ int32_t *>(swTail.GetPhyAddr());
                    int32_t tailCnt = 0;
                    for (int32_t i = vecU; i < uniqueCold; ++i) {
                        const int32_t h = int32_t(ordPtr[i]);
                        if (valuesPtr[h] < 0) {
                            valuesPtr[h] = int16_t(-(mFound + 2));
                            swPtr[tailCnt++] = keysPtr[h];
                            ++mFound;
                        }
                    }
                    if (tailCnt > 0) {
                        Sync<HardEvent::S_MTE3>();
                        DataCopyPad(swapHostG[swapBase + mFound - tailCnt], swTail,
                                    DataCopyExtParams{1, uint32_t(tailCnt * sizeof(int32_t)), 0, 0, 0});
                        Sync<HardEvent::MTE3_S>();
                    }
                }
            }
            misses = mFound;
        }
        if (int64_t(totalHits) + int64_t(misses) > int64_t(d.geometry[21]) || totalHits + misses > hot) {
            error = totalHits + misses;
            Publish(true);
            return;
        }

        // =====================================================================
        // PHASE 3: 512-wide double-buffered PartitionLru512Vec -> direct globalLru
        //   keys[] and extra[] are now 100% free! hitBitmap16 sits at order[7808].
        // =====================================================================
        const bool lruSplitsInKeys = (hot <= hSize);
        auto evictFull16 = keys[0].ReinterpretCast<int16_t>();
        auto hitsFull16 = lruSplitsInKeys ? keys[hot / 2].ReinterpretCast<int16_t>()
                                          : extra[4160].ReinterpretCast<int16_t>();
        int32_t hits = 0, evictCnt = 0;
        const bool onlyHoles = d.ages && holeCount + totalHits == hot;
        int32_t prefix = 0;
        AgeSuffixes suffixes;
        int32_t deferred = 0;
        if (d.ages) {
            deferred = Read<int32_t>(d.pendingAge, int64_t(state) * kPendingAgeStride);
            Sync<HardEvent::S_MTE2>();
            LoadSuffixes(suffixes, deferred < INT16_MAX ? deferred + 1 : INT16_MAX);
        }
        // Without hits, a full or entirely empty queue is already in victim order.
        // Mixed rows still need the stable empty-first partition.
        if (d.ages && totalHits == 0 && (!needHoles || onlyHoles)) {
            // DMA the queue directly into the victim buffer, retaining bounds checks.
            auto minV = extra[0].ReinterpretCast<int16_t>();
            auto maxV = extra[256].ReinterpretCast<int16_t>();
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(evictFull16, globalLru[lruRowBase],
                        DataCopyExtParams{1, uint32_t(hot * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            Sync<HardEvent::S_V>();
            Duplicate(minV, int16_t(hot), 512);
            Duplicate(maxV, int16_t(-1), 512);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::MTE2_V>();
            for (int32_t off = 0; off < hot; off += 512) {
                Min(minV, minV, evictFull16[off], 512);
                Max(maxV, maxV, evictFull16[off], 512);
                PipeBarrier<PIPE_V>();
            }
            if (!ValidateLruMinMax512Vec(minV, maxV, extra[512].ReinterpretCast<float>(), extra[1024])) {
                error = -1;
                Publish(true);
                return;
            }
            evictCnt = hot;
            // All slots survived hit filtering. Leave next at P-1 so FinishSuffixRanks
            // does not convert these lengths again. ExcludePrefix handles an empty row.
            for (int32_t a = 0; a < int32_t(d.probationAge); ++a) {
                suffixes.count[a] = hot - suffixes.cut[a];
            }
        } else {
            constexpr int32_t p3Chunk = 512;
            auto hitBitmap16 = order[kHitBmOff].ReinterpretCast<uint16_t>();
            LocalTensor<int16_t> lruBufs[2] = {
                extra[0].ReinterpretCast<int16_t>(),
                extra[256].ReinterpretCast<int16_t>()
            };
            auto slot32 = extra[512];
            auto tmp32 = extra[1024];
            auto byteOff = extra[1536];
            auto slotF = extra[2048].ReinterpretCast<float>();
            auto w16 = extra[2560].ReinterpretCast<uint16_t>();
            auto b16 = extra[2816].ReinterpretCast<uint16_t>();
            auto hitOut16 = extra[3072].ReinterpretCast<uint16_t>();
            auto missOut16 = extra[3328].ReinterpretCast<uint16_t>();
            auto minV = extra[3584].ReinterpretCast<int16_t>();
            auto maxV = extra[3840].ReinterpretCast<int16_t>();
            auto hitMask = extra[4096].ReinterpretCast<uint8_t>();
            auto missMask = extra[4112].ReinterpretCast<uint8_t>();
            auto bitLut16 = extra[4128].ReinterpretCast<uint16_t>();
            for (int32_t bi = 0; bi < 16; ++bi) bitLut16.SetValue(bi, uint16_t(1U << bi));
            Sync<HardEvent::S_V>();
            Duplicate(minV, int16_t(hot), p3Chunk);
            Duplicate(maxV, int16_t(-1), p3Chunk);
            PipeBarrier<PIPE_V>();
            GatherMaskParams gParams16;
            gParams16.repeatTimes = 1;
            gParams16.src0BlockStride = 1;
            gParams16.src0RepeatStride = 8;
            gParams16.src1RepeatStride = 8;

            const int32_t lruChunks = hot / p3Chunk;
            auto *evDst = reinterpret_cast<__ubuf__ int16_t *>(evictFull16.GetPhyAddr());
            auto *htDst = reinterpret_cast<__ubuf__ int16_t *>(hitsFull16.GetPhyAddr());
            static constexpr event_t kPingEv[2] = {EVENT_ID4, EVENT_ID5};

            Sync<HardEvent::S_MTE2>();
            DataCopyPad(lruBufs[0], globalLru[lruRowBase],
                        DataCopyExtParams{1, uint32_t(p3Chunk * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kPingEv[0]);
            for (int32_t c = 0; c < lruChunks; ++c) {
                const int32_t cur = c & 1;
                const int32_t nxt = cur ^ 1;
                if (c + 1 < lruChunks) {
                    if (c >= 1) WaitFlag<HardEvent::V_MTE2>(kPingEv[nxt]);
                    DataCopyPad(lruBufs[nxt], globalLru[lruRowBase + (c + 1) * p3Chunk],
                                DataCopyExtParams{1, uint32_t(p3Chunk * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kPingEv[cur]);
                uint64_t hitCnt = 0, missCnt = 0;
                PartitionLru512Vec(
                    lruBufs[cur], hitBitmap16, bitLut16, slot32, tmp32, byteOff, slotF,
                    w16, b16, hitOut16, missOut16, minV, maxV, hitMask, missMask,
                    gParams16, hitCnt, missCnt);
                const bool checkPrefix = needHoles && !onlyHoles && prefix >= 0;
                if (checkPrefix) GatherOccupiedMask(occupied16, slot32, byteOff, w16, b16, slotF, hitMask);
                if (c + 2 < lruChunks) SetFlag<HardEvent::V_MTE2>(kPingEv[cur]);
                const int32_t hc = int32_t(hitCnt);
                const int32_t mc = int32_t(missCnt);
                if (hc > 0 || mc > 0) {
                    Sync<HardEvent::V_S>();
                    if (checkPrefix) prefix = ExtendHolePrefix(hitMask.ReinterpretCast<uint32_t>(), c * p3Chunk, prefix);
                    if (hc > 0) {
                        CopyInt16Fast(htDst + hits, reinterpret_cast<const __ubuf__ int16_t *>(hitOut16.GetPhyAddr()), hc);
                        hits += hc;
                    }
                    if (mc > 0) {
                        if (d.ages && !onlyHoles) {
                            CountSuffixTile(suffixes, missMask, c * p3Chunk, mc, evictCnt);
                        }
                        CopyInt16Fast(evDst + evictCnt, reinterpret_cast<const __ubuf__ int16_t *>(missOut16.GetPhyAddr()), mc);
                        evictCnt += mc;
                    }
                    Sync<HardEvent::S_V>();
                }
            }
            if (!ValidateLruMinMax512Vec(minV, maxV, slotF, slot32) ||
                hits != totalHits || evictCnt != hot - totalHits) {
                error = -1;
                Publish(true);
                return;
            }
        }

        if (d.ages) {
            FinishSuffixRanks(suffixes, evictCnt);
            if (onlyHoles) {
                ExcludePrefix(suffixes, evictCnt, evictCnt);
            } else if (prefix > 0) {
                ExcludePrefix(suffixes, evictCnt, prefix);
            } else if (prefix < 0) {
                PackHoles(evictFull16, occupied16.ReinterpretCast<uint32_t>(), evictCnt, suffixes);
            }
            const int32_t endOlder = evictCnt - LiveSuffix(suffixes, int32_t(d.probationAge) - 1);
            GlobalTensor<int16_t> row;
            row.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]) + lruRowBase);
            WriteAgeRun(row, evictFull16, 0, 0, evictCnt, misses > endOlder ? misses : endOlder);
            Store(d.pointers[7], lruRowBase + evictCnt, hitsFull16, hits);
            SaveSuffixes(hits, 0, &suffixes);
            if (deferred) Scalar(d.pendingAge, int64_t(state) * kPendingAgeStride, 0);
        } else {
            // Write updated globalLru directly in 3 contiguous transfers
            const int32_t remaining = hot - totalHits - misses;
            Sync<HardEvent::S_MTE3>();
            if (remaining > 0) {
                WriteAlignedU16(globalLru, lruRowBase, evictFull16, misses, remaining);
            }
            if (misses > 0) {
                WriteAlignedU16(globalLru, lruRowBase + remaining, evictFull16, 0, misses);
            }
            if (hits > 0) {
                DataCopyPad(globalLru[lruRowBase + remaining + misses], hitsFull16[0],
                            DataCopyExtParams{1, uint32_t(hits * sizeof(int16_t)), 0, 0, 0});
            }
            Sync<HardEvent::MTE3_S>();
        }

        // Save evictSlots16[0..misses) in order[0] so keys[] is completely free!
        auto evictSlots16 = order.ReinterpretCast<int16_t>();
        if (misses > 0) {
            CopyInt16Fast(reinterpret_cast<__ubuf__ int16_t *>(evictSlots16.GetPhyAddr()),
                          reinterpret_cast<const __ubuf__ int16_t *>(evictFull16.GetPhyAddr()), misses);
            auto *evPadPtr = reinterpret_cast<__ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            const int32_t evPadEnd = (misses + 63) & ~63;
            for (int32_t z = misses; z < evPadEnd; ++z) evPadPtr[z] = 0;
        }

        // =====================================================================
        // PHASE 4: 512-wide PIPE_V swapDevG + globalTags update (keys[] is free!)
        // =====================================================================
        if (misses > 0) {
            auto blkTile = keys[0];
            PreloadHotBlocks(blkTile);
            auto swDevBuf = keys[512];
            auto tmpA = keys[1024];
            auto tmpB = keys[1536];
            auto tmpF = keys[2048].ReinterpretCast<float>();
            Sync<HardEvent::S_V>();
            for (int32_t r = 0; r < misses; r += 512) {
                const int32_t n = misses - r < 512 ? misses - r : 512;
                const int32_t nVec = (n + 63) & ~63;
                MapSlotsToDevBlock128Vec(swDevBuf, evictSlots16[r], blkTile, tmpA, tmpB, tmpF, nVec);
                Sync<HardEvent::V_MTE3>();
                DataCopyPad(swapDevG[swapBase + r], swDevBuf,
                            DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_V>();
            }
            Sync<HardEvent::V_S>();

            constexpr int32_t kTagScatterThreshold = 64;
            Sync<HardEvent::MTE3_MTE2>();
            auto *evPtr = reinterpret_cast<const __ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            if (misses <= kTagScatterThreshold || hot > hSize) {
                auto swChunk = keys[0];
                auto scatterStage = keys[512];
                auto *shPtr = reinterpret_cast<const __ubuf__ int32_t *>(swChunk.GetPhyAddr());
                auto *stPtr = reinterpret_cast<__ubuf__ int32_t *>(scatterStage.GetPhyAddr());
                for (int32_t r = 0; r < misses; r += 64) {
                    const int32_t n = misses - r < 64 ? misses - r : 64;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(swChunk, swapHostG[swapBase + r],
                                DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                    for (int32_t i = 0; i < n; ++i) stPtr[i * 8] = shPtr[i];
                    FlushScatteredTagBatch(globalTags, tagRowBase, scatterStage, evPtr + r, n);
                }
            } else {
                auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
                auto swChunkBuf = extra[0];
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(keys, globalTags[tagRowBase],
                            DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                for (int32_t r = 0; r < misses; r += 1024) {
                    const int32_t n = misses - r < 1024 ? misses - r : 1024;
                    DataCopyPad(swChunkBuf, swapHostG[swapBase + r],
                                DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                    auto *shPtr = reinterpret_cast<const __ubuf__ int32_t *>(swChunkBuf.GetPhyAddr());
                    ScatterTagsInUb4x(keysPtr, evPtr + r, shPtr, n);
                    Sync<HardEvent::S_MTE2>();
                }
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(globalTags[tagRowBase], keys,
                            DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
        }

        // =====================================================================
        // PHASE 5: Reuse CoopEmitRows(first, 1, ...) (100% PIPE_V, 512-wide double-buffered!)
        // =====================================================================
        Sync<HardEvent::MTE3_MTE2>();
        CoopEmitRows(first, 1, first, end, references, misses, false, evictSlots16);
    }

    __aicore__ inline void ProcessCoopEntry()
    {
        int32_t validRows = rows;
        if (d.pointers[18]) {
            validRows = Read<int32_t>(d.pointers[18]);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        if (d.geometry[25] != 0) {
            int32_t G = 0;
            bool allInvalid = true;
            const int32_t stateRows = int32_t(d.geometry[5]);
            const int32_t tagRows = int32_t(d.geometry[6]);
            bool cachedStates = false;
            if (validRows > 0 && d.pointers[2] && stateRows > 0 && stateRows <= 512) {
                GlobalTensor<int32_t> stG;
                stG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[2]));
                DataCopyPad(order[0], stG[0], DataCopyExtParams{1, uint32_t(stateRows * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                cachedStates = true;
            }
            if (validRows > 0) {
                if (!d.pointers[1]) {
                    G = validRows;
                    for (int32_t r = 0; r < validRows; ++r) {
                        int32_t st = r;
                        if (d.pointers[2]) {
                            st = (r < stateRows) ? (cachedStates ? order.GetValue(r) : Read<int32_t>(d.pointers[2], r)) : -1;
                        }
                        if (st >= 0 && st < tagRows) {
                            allInvalid = false;
                            break;
                        }
                    }
                } else {
                    GlobalTensor<int32_t> reqG;
                    reqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[1]));
                    DataCopyPad(io, reqG[0], DataCopyExtParams{1, uint32_t(validRows * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                    int32_t prev = -1;
                    for (int32_t r = 0; r < validRows; ++r) {
                        const int32_t req = io.GetValue(r);
                        if (r == 0 || req != prev) {
                            ++G;
                            prev = req;
                            if (allInvalid) {
                                int32_t st = req;
                                if (d.pointers[2]) {
                                    st = (req >= 0 && req < stateRows)
                                        ? (cachedStates ? order.GetValue(req) : Read<int32_t>(d.pointers[2], req))
                                        : -1;
                                }
                                if (st >= 0 && st < tagRows) allInvalid = false;
                            }
                        }
                    }
                }
            }
            const int32_t blockDim = int32_t(d.geometry[27]);
            const int32_t p1Cols = int32_t(d.geometry[8]);
            const int32_t b = GetBlockIdx();
            if (validRows == 0 || allInvalid) {
                for (int32_t r = b; r < rows; r += blockDim) {
                    ResetGroupState();
                    first = r;
                    end = r + 1;
                    Publish(false);
                }
                return;
            }
            // Runtime single-core vs multi-core dispatch (identical across all cores,
            // decided strictly before any SyncAll). When request concurrency saturates
            // the chip (G * kMinCoopCores > blockDim), each core handles its assigned
            // groups independently via ProcessSingleGroup with ZERO SyncAll and ZERO
            // GM workspace traffic. Otherwise, a single cooperative wave (k >= kMinCoopCores)
            // spreads each request group across multiple AIV cores.
            constexpr int32_t kMinCoopCores = 2;
            if (G * kMinCoopCores <= blockDim) {
                ProcessCooperative(validRows, G, blockDim, p1Cols);
                return;
            }
            // High-concurrency single-core-per-group path (zero SyncAll, zero workspace):
            // Track whether io[0..validRows) still holds req_ids: Publish(false) and
            // ProcessSingleGroup* overwrite io, so any subsequent group scan must reload reqG.
            bool ioReqValid = true;
            // 1. Clear tail graph-padding rows [validRows..rows).
            for (int32_t r = validRows + b; r < rows; r += blockDim) {
                ResetGroupState();
                first = r;
                end = r + 1;
                Publish(false);
                ioReqValid = false;
            }
            // 2. Process assigned request groups g = b, b + blockDim, ...
            for (int32_t g = b; g < G; g += blockDim) {
                int32_t gFirst = g;
                int32_t gEnd = g + 1;
                if (d.pointers[1]) {
                    if (!ioReqValid) {
                        GlobalTensor<int32_t> reqG;
                        reqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[1]));
                        Sync<HardEvent::S_MTE2>();
                        DataCopyPad(io, reqG[0], DataCopyExtParams{1, uint32_t(validRows * sizeof(int32_t)), 0, 0, 0},
                                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                        Sync<HardEvent::MTE2_S>();
                        ioReqValid = true;
                    }
                    int32_t groups = 0, prev = -1;
                    gFirst = -1;
                    gEnd = validRows;
                    for (int32_t row = 0; row < validRows; ++row) {
                        const int32_t req = io.GetValue(row);
                        if (row == 0 || req != prev) {
                            if (groups == g) gFirst = row;
                            else if (groups == g + 1) {
                                gEnd = row;
                                break;
                            }
                            ++groups;
                        }
                        prev = req;
                    }
                }
                if (gFirst >= 0 && gFirst < gEnd) {
                    ioReqValid = false;
                    ResetGroupState();
                    first = gFirst;
                    end = gEnd;
                    const bool valid = BindRow(first, validRows);
                    if (!valid) {
                        Publish(false);
                    } else if (PublishResident()) {
                        if (d.ages) DeferAgeIncrement();
                    } else {
                        const bool canVecSingle =
                            request >= 0 && request < int32_t(d.geometry[7]) &&
                            state >= 0 && state < int32_t(d.geometry[11]) &&
                            ((hot <= hashSize) || (hot / 2 <= hashSize && extraWords >= 4160 + hot / 2));
                        if (canVecSingle) {
                            ProcessSingleGroupVec(p1Cols);
                        } else if (d.ages) {
                            // Compact ages require the vector path.
                            error = -1;
                            Publish(true);
                        } else {
                            ProcessSingleGroup();
                        }
                    }
                }
            }
            return;
        }
    }

    // A Resident-only group defers its uniform increment until the next Hot access.
    __aicore__ inline void DeferAgeIncrement()
    {
        int64_t offset = int64_t(state) * vllm_ascend::hisparse::kPendingAgeStride;
        int32_t pending = Read<int32_t>(d.pendingAge, offset);
        if (pending < INT16_MAX) Scalar(d.pendingAge, offset, pending + 1);
    }

    __aicore__ inline void ProcessLegacyEntry()
    {
        int32_t validRows = rows;
        if (d.pointers[18]) {
            validRows = Read<int32_t>(d.pointers[18]);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        const bool grouped = d.pointers[1] && rows <= 2 * kTile;
        first = GetBlockIdx();
        end = first + 1;
        bool valid = BindRow(first, validRows);
        if (!grouped) {
            if (valid && PublishResident()) return;
            if (first < validRows && first && d.pointers[1] && Request(first - 1) == request) return;
            while (d.pointers[1] && end < validRows && Request(end) == request) ++end;
        } else {
            if (!SelectGroup(validRows)) return;
            valid = BindRow(first, validRows);
            if (valid && PublishResident()) return;
        }
        if (!valid) {
            Publish(false);
            return;
        }
        ProcessSingleGroup();
    }

    // Unified single-core-per-group execution shared by TILING_KEY=0 (ProcessLegacyEntry)
    // and TILING_KEY=1 high-concurrency dispatch (ProcessCoopEntry). Expects ResetGroupState()
    // + first/end + BindRow(first, validRows) already completed for a valid group.
    __aicore__ __attribute__((noinline)) void ProcessSingleGroup()
    {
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
        const int64_t tagRowBase = int64_t(state) * hot;
        static constexpr event_t kPingEv[2] = {EVENT_ID4, EVENT_ID5};
        int32_t uniqueHits = 0;
        const bool vecLegacyTags = useVecHash && (hot % 512 == 0) && (extraWords >= 15 * 512 + 96);
        if (vecLegacyTags) {
            constexpr int32_t p2Chunk = 512;
            constexpr int32_t p2MaskWords = (p2Chunk / 16) / 2;
            LocalTensor<int32_t> tagBufs[2] = {extra[0 * p2Chunk], extra[1 * p2Chunk]};
            auto tSafe = extra[2 * p2Chunk];
            auto tA = extra[3 * p2Chunk];
            auto tB = extra[4 * p2Chunk];
            auto tH0 = extra[5 * p2Chunk];
            auto tK0 = extra[6 * p2Chunk];
            auto tH1 = extra[7 * p2Chunk];
            auto tTmp1 = extra[8 * p2Chunk];
            auto tTmp2 = extra[9 * p2Chunk];
            auto floats = extra[10 * p2Chunk].ReinterpretCast<float>();
            auto idxTile = extra[11 * p2Chunk];
            auto fSafe = extra[12 * p2Chunk].ReinterpretCast<float>();
            auto tZeros = extra[13 * p2Chunk];
            auto collOutBuf = extra[14 * p2Chunk];
            const int32_t mOff = 15 * p2Chunk;
            auto vPosMask = extra[mOff + 0 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vExact0 = extra[mOff + 1 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vColl0 = extra[mOff + 2 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vExact1 = extra[mOff + 3 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vColl1 = extra[mOff + 4 * p2MaskWords].ReinterpretCast<uint8_t>();
            auto vTmpMask = extra[mOff + 5 * p2MaskWords].ReinterpretCast<uint8_t>();
            CreateVecIndex(idxTile, int32_t(0), uint32_t(p2Chunk));
            Duplicate(tZeros, int32_t(0), p2Chunk);
            PipeBarrier<PIPE_V>();
            GatherMaskParams gParams;
            gParams.repeatTimes = 1;
            gParams.src0BlockStride = 1;
            gParams.src0RepeatStride = 8;
            gParams.src1RepeatStride = 8;

            const int32_t tagChunks = hot / p2Chunk;
            auto *keysPtr = reinterpret_cast<const __ubuf__ int32_t *>(keys.GetPhyAddr());
            auto *valuesPtr = reinterpret_cast<__ubuf__ int16_t *>(values.GetPhyAddr());
            auto *bmPtr = reinterpret_cast<__ubuf__ uint32_t *>(hitBitmap.GetPhyAddr());
            const int32_t hSize = hashSize;

            Sync<HardEvent::S_MTE2>();
            DataCopyPad(tagBufs[0], globalTags[tagRowBase],
                        DataCopyExtParams{1, uint32_t(p2Chunk * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kPingEv[0]);
            for (int32_t c = 0; c < tagChunks; ++c) {
                const int32_t cur = c & 1;
                const int32_t nxt = cur ^ 1;
                const int32_t base = c * p2Chunk;
                if (c + 1 < tagChunks) {
                    if (c >= 1) WaitFlag<HardEvent::V_MTE2>(kPingEv[nxt]);
                    DataCopyPad(tagBufs[nxt], globalTags[tagRowBase + base + p2Chunk],
                                DataCopyExtParams{1, uint32_t(p2Chunk * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kPingEv[cur]);
                auto curTags = tagBufs[cur];
                Cast(floats, curTags, RoundMode::CAST_NONE, p2Chunk);
                Max(tSafe, curTags, tZeros, p2Chunk);
                PipeBarrier<PIPE_V>();
                if (c + 2 < tagChunks) SetFlag<HardEvent::V_MTE2>(kPingEv[cur]);
                CompareScalar(vPosMask, floats, 0.0f, CMPMODE::GE, p2Chunk);
                PipeBarrier<PIPE_V>();

                const uint64_t coll1Cnt = VecHash2ProbeTags(
                    tSafe, tA, tB, tH0, tK0, tH1, tTmp1, collOutBuf, floats, fSafe, tZeros,
                    vPosMask, vExact0, vColl0, vExact1, vColl1, vTmpMask, gParams, p2Chunk);

                uint64_t exactCnt = 0;
                GatherMask(tTmp1, tH0, vExact0.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, exactCnt);
                if (exactCnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tTmp2, idxTile, vExact0.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, posCnt);
                }
                if (coll1Cnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tA, idxTile, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, posCnt);
                    GatherMask(tB, tH1, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, posCnt);
                }
                PipeBarrier<PIPE_V>();
                if (exactCnt > 0 || coll1Cnt > 0) {
                    Sync<HardEvent::V_S>();
                    if (exactCnt > 0) {
                        auto *hPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp1.GetPhyAddr());
                        auto *pPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp2.GetPhyAddr());
                        const int32_t eN = int32_t(exactCnt);
                        for (int32_t i = 0; i < eN; ++i) {
                            const int32_t h = hPtr[i];
                            const int32_t slot = base + pPtr[i];
                            bmPtr[slot >> 5] |= (uint32_t(1) << (slot & 31));
                            if (valuesPtr[h] < 0) {
                                valuesPtr[h] = int16_t(slot);
                                ++uniqueHits;
                            } else if (slot < int32_t(valuesPtr[h])) {
                                valuesPtr[h] = int16_t(slot);
                            }
                        }
                    }
                    if (coll1Cnt > 0) {
                        auto *cHostPtr = reinterpret_cast<const __ubuf__ int32_t *>(collOutBuf.GetPhyAddr());
                        auto *cPosPtr = reinterpret_cast<const __ubuf__ int32_t *>(tA.GetPhyAddr());
                        auto *cH1Ptr = reinterpret_cast<const __ubuf__ int32_t *>(tB.GetPhyAddr());
                        const int32_t cN = int32_t(coll1Cnt);
                        for (int32_t i = 0; i < cN; ++i) {
                            int32_t hStart = cH1Ptr[i] + 1;
                            if (hStart == hSize) hStart = 0;
                            const int32_t h = LookupFindAt(cHostPtr[i], hStart, keysPtr, hSize);
                            if (h >= 0) {
                                const int32_t slot = base + cPosPtr[i];
                                bmPtr[slot >> 5] |= (uint32_t(1) << (slot & 31));
                                if (valuesPtr[h] < 0) {
                                    valuesPtr[h] = int16_t(slot);
                                    ++uniqueHits;
                                } else if (slot < int32_t(valuesPtr[h])) {
                                    valuesPtr[h] = int16_t(slot);
                                }
                            }
                        }
                    }
                    Sync<HardEvent::S_V>();
                }
            }
            Sync<HardEvent::V_S>();
        } else {
            const int32_t tagsChunk = permWords >= 4096 ? 2048 : (permWords >= 1024 ? 512 : kTile);
            LocalTensor<int32_t> tagBufs[2] = {
                permWords >= 1024 ? order[0] : io[0],
                permWords >= 1024 ? order[tagsChunk] : io[kTile],
            };
            const int32_t tagChunks = (hot + tagsChunk - 1) / tagsChunk;
            Sync<HardEvent::S_MTE2>();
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
        // LRU is oldest-first and always a permutation of the hot slots.
        auto perm = order.ReinterpretCast<int16_t>();
        GlobalTensor<int16_t> globalLru;
        globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]));
        const int64_t lruRowBase = int64_t(state) * hot;
        int32_t hits = 0, evictable = 0;
        const bool vecLegacyLru = (hot % 512 == 0) && (hot <= 32766) && (extraWords >= 4160);
        if (vecLegacyLru) {
            constexpr int32_t p3Chunk = 512;
            auto hitBitmap16 = order[permWords].ReinterpretCast<uint16_t>();
            LocalTensor<int16_t> lruBufs[2] = {
                extra[0].ReinterpretCast<int16_t>(),
                extra[256].ReinterpretCast<int16_t>()
            };
            auto slot32 = extra[512];
            auto tmp32 = extra[1024];
            auto byteOff = extra[1536];
            auto slotF = extra[2048].ReinterpretCast<float>();
            auto w16 = extra[2560].ReinterpretCast<uint16_t>();
            auto b16 = extra[2816].ReinterpretCast<uint16_t>();
            auto hitOut16 = extra[3072].ReinterpretCast<uint16_t>();
            auto missOut16 = extra[3328].ReinterpretCast<uint16_t>();
            auto minV = extra[3584].ReinterpretCast<int16_t>();
            auto maxV = extra[3840].ReinterpretCast<int16_t>();
            auto hitMask = extra[4096].ReinterpretCast<uint8_t>();
            auto missMask = extra[4112].ReinterpretCast<uint8_t>();
            auto bitLut16 = extra[4128].ReinterpretCast<uint16_t>();
            for (int32_t bi = 0; bi < 16; ++bi) bitLut16.SetValue(bi, uint16_t(1U << bi));
            Sync<HardEvent::S_V>();
            Duplicate(minV, int16_t(hot), p3Chunk);
            Duplicate(maxV, int16_t(-1), p3Chunk);
            PipeBarrier<PIPE_V>();
            GatherMaskParams gParams16;
            gParams16.repeatTimes = 1;
            gParams16.src0BlockStride = 1;
            gParams16.src0RepeatStride = 8;
            gParams16.src1RepeatStride = 8;

            const int32_t lruChunks = hot / p3Chunk;
            auto *permPtr = reinterpret_cast<__ubuf__ int16_t *>(perm.GetPhyAddr());
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(lruBufs[0], globalLru[lruRowBase],
                        DataCopyExtParams{1, uint32_t(p3Chunk * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(kPingEv[0]);
            for (int32_t c = 0; c < lruChunks; ++c) {
                const int32_t cur = c & 1;
                const int32_t nxt = cur ^ 1;
                if (c + 1 < lruChunks) {
                    if (c >= 1) WaitFlag<HardEvent::V_MTE2>(kPingEv[nxt]);
                    DataCopyPad(lruBufs[nxt], globalLru[lruRowBase + (c + 1) * p3Chunk],
                                DataCopyExtParams{1, uint32_t(p3Chunk * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(kPingEv[nxt]);
                }
                WaitFlag<HardEvent::MTE2_V>(kPingEv[cur]);
                uint64_t hitCnt = 0, missCnt = 0;
                PartitionLru512Vec(
                    lruBufs[cur], hitBitmap16, bitLut16, slot32, tmp32, byteOff, slotF,
                    w16, b16, hitOut16, missOut16, minV, maxV, hitMask, missMask,
                    gParams16, hitCnt, missCnt);
                if (c + 2 < lruChunks) SetFlag<HardEvent::V_MTE2>(kPingEv[cur]);
                const int32_t hc = int32_t(hitCnt);
                const int32_t mc = int32_t(missCnt);
                if (hc > 0 || mc > 0) {
                    Sync<HardEvent::V_S>();
                    if (hc > 0) {
                        CopyInt16Fast(permPtr + hits,
                                      reinterpret_cast<const __ubuf__ int16_t *>(hitOut16.GetPhyAddr()), hc);
                        hits += hc;
                    }
                    if (mc > 0) {
                        auto *mPtr = reinterpret_cast<const __ubuf__ int16_t *>(missOut16.GetPhyAddr());
                        for (int32_t i = 0; i < mc; ++i) {
                            permPtr[hot - 1 - evictable++] = mPtr[i];
                        }
                    }
                    Sync<HardEvent::S_V>();
                }
            }
            if (!ValidateLruMinMax512Vec(minV, maxV, slotF, slot32)) {
                error = -1;
            }
        } else {
            constexpr int32_t kLruChunk = 1024;
            const int32_t lruBufBase = permWords + hitBitmapWords;
            LocalTensor<int16_t> lruBufs[2] = {
                order[lruBufBase].ReinterpretCast<int16_t>(),
                order[lruBufBase + 512].ReinterpretCast<int16_t>(),
            };
            const int32_t lruChunks = (hot + kLruChunk - 1) / kLruChunk;
            Sync<HardEvent::S_MTE2>();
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
                    auto *bmPtr = reinterpret_cast<__ubuf__ uint32_t *>(hitBitmap.GetPhyAddr());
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
        if (int64_t(hits) + int64_t(misses) > int64_t(d.geometry[21]) || hits + misses > hot) error = hits + misses;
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

    __aicore__ __attribute__((noinline)) void Publish(bool valid)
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
        if (!valid) {
            // Vectorized empty-row fill for idle DP ranks / padded rows / invalid state:
            // eliminates scalar per-element Publish(false) stalls (~653 us -> ~15 us).
            const int32_t negChunk = (orderWords >= 2048 && topk >= 2048) ? 2048 : kTile;
            auto negBuf = (negChunk == 2048) ? order : io[0];
            auto zeroBuf = io[kTile];
            Duplicate(negBuf, int32_t(-1), negChunk);
            Duplicate(zeroBuf, int32_t(0), kTile);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_MTE3>();
            GlobalTensor<int32_t> devG, hostG, attnG, vcG, scG, errG;
            if (deviceOut) devG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(deviceOut));
            if (hostOut) hostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hostOut));
            if (attentionOut) attnG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(attentionOut));
            if (d.pointers[11]) vcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[11]));
            if (d.pointers[14]) scG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[14]));
            if (d.pointers[17]) errG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[17]));
            GlobalTensor<uint8_t> maskB;
            GlobalTensor<int32_t> maskW;
            if (maskOut) {
                if (byteMask) maskB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(maskOut));
                else maskW.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(maskOut));
            }
            const int64_t vcStride = d.geometry[20];
            for (int32_t row = first; row < end; ++row) {
                for (int32_t base = 0; base < topk; base += negChunk) {
                    const uint32_t bytes = uint32_t((topk - base < negChunk ? topk - base : negChunk) * sizeof(int32_t));
                    if (deviceOut) {
                        DataCopyPad(devG[int64_t(row) * topk + base], negBuf, DataCopyExtParams{1, bytes, 0, 0, 0});
                    }
                    if (hostOut) {
                        DataCopyPad(hostG[int64_t(row) * topk + base], negBuf, DataCopyExtParams{1, bytes, 0, 0, 0});
                    }
                    if (attentionOut) {
                        DataCopyPad(attnG[int64_t(row) * attentionStride + base], negBuf, DataCopyExtParams{1, bytes, 0, 0, 0});
                    }
                }
                if (maskOut) {
                    for (int32_t base = 0; base < topk; base += kTile) {
                        const int32_t ext = topk - base < kTile ? topk - base : kTile;
                        if (byteMask) {
                            DataCopyPad(maskB[int64_t(row) * topk + base], zeroBuf.ReinterpretCast<uint8_t>(),
                                        DataCopyExtParams{1, uint32_t(ext), 0, 0, 0});
                        } else {
                            DataCopyPad(maskW[int64_t(row) * topk + base], zeroBuf,
                                        DataCopyExtParams{1, uint32_t(ext * sizeof(int32_t)), 0, 0, 0});
                        }
                    }
                }
                if (d.pointers[11]) {
                    DataCopyPad(vcG[int64_t(row) * vcStride], zeroBuf, DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
                }
                if (d.pointers[14]) {
                    DataCopyPad(scG[row], zeroBuf, DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
                }
                if (d.pointers[17]) {
                    DataCopyPad(errG[int64_t(row) * 8], zeroBuf, DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                }
            }
            Sync<HardEvent::MTE3_S>();
            return;
        }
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
    int32_t rows, topk, hot, hashSize, permWords, orderWords, valuesBytes, extraWords = 0;
    int32_t first = 0, end = 0, request = -1, state = -1;
    int32_t references = 0, uniqueCold = 0, misses = 0, error = 0;
    bool hotBlkCached = false;
    bool useVecHash = false;
    bool isPow2Hash = false;
    uint32_t hashMask = 0;
    uint32_t hashKeepShift = 0;
    // Last valid page/block-table entries cached by Translate/Physical.
    int32_t reqCol = -1, reqPage = 0, stCol = -1, stPage = 0, blkCol = -1, blkPage = 0;
    TBuf<TPosition::VECCALC> keysBuffer, valuesBuffer, orderBuffer, ioBuffer, extraBuffer;
    LocalTensor<int32_t> keys, order, io, extra, hotBlkCache;
    LocalTensor<int16_t> values;
};

}  // namespace
