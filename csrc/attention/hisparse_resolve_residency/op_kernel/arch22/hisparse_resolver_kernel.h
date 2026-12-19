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

struct HiSparseArch22Params {
    uint64_t pLogical;
    uint64_t pRequests;
    uint64_t pStates;
    uint64_t pSource;
    uint64_t pResident;
    uint64_t pHotTable;
    uint64_t pTags;
    uint64_t pLru;
    uint64_t pPhysical;
    uint64_t pAttention;
    uint64_t pResolved;
    uint64_t pCounts;
    uint64_t pSwapHost;
    uint64_t pSwapDevice;
    uint64_t pSwapCounts;
    uint64_t pMissMask;
    uint64_t pErrors;
    uint64_t pValidRows;
    uint64_t pWorkspace;
    int64_t logicalStride;
    int64_t sourceStride;
    int64_t residentStride;
    int64_t hotTableStride;
    int64_t attentionStride;
    int64_t attentionBlockStride;
    int64_t countsStride;
    int64_t hostRows;
    int64_t sourceColumns;
    int64_t residentColumns;
    int64_t residentNullBlock;
    int64_t maxUnionRows;
    int64_t attentionCapacity;
    uint64_t coopGroupStrideBytes;
    int32_t rows;
    int32_t topk;
    int32_t hotSlots;
    int32_t stateIndexCount;
    int32_t tagRows;
    int32_t sourceRows;
    int32_t sourceBlockSize;
    int32_t residentRows;
    int32_t residentBlockSize;
    int32_t hotBlockSize;
    int32_t hashSize;
    int32_t byteMissMask;
    int32_t coopEnabled;
    int32_t usedCoreNum;
    uint32_t ubBytes;
};

namespace {
using namespace AscendC;
using namespace vllm_ascend::hisparse;
constexpr int32_t kMissKey = int32_t(0x80000000U);
constexpr int32_t kHostMask = 0x7FFFFFFF;
constexpr int32_t kTile = int32_t(kResolverArch22Tile);
constexpr int32_t kMaxResidentColumns = int32_t(kResolverArch22MaxResidentColumns);
constexpr int32_t kTagBatch = 32;
constexpr uint64_t kResidentNullBlockFp32Limit = kResolverFp32ExactLimit;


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
    SetFlag<event>(EVENT_ID7);
    WaitFlag<event>(EVENT_ID7);
}

template <typename T>
__aicore__ inline LocalTensor<T> MakeUbTensor(uint32_t byteAddr, uint32_t elemCount)
{
    return LocalTensor<T>(TPosition::VECCALC, byteAddr, elemCount);
}

template <typename T>
__aicore__ inline __ubuf__ T *MakeUbPtr(uint32_t byteAddr)
{
    return reinterpret_cast<__ubuf__ T *>(uint64_t(byteAddr));
}

template <typename T>
__aicore__ inline GlobalTensor<T> MakeGmTensor(uint64_t addr)
{
    GlobalTensor<T> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(addr));
    return g;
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
            const uint64_t n64 = uint64_t(uint32_t(rem >> 2));
            for (uint64_t j = 0; j < n64; ++j) d64[j] = s64[j];
            i += int32_t(n64 << 2);
        } else {
            const auto *s64 = reinterpret_cast<const __ubuf__ uint64_t *>(sAddr & ~uintptr_t(7U));
            const uint32_t shR = sOff << 4;
            const uint32_t shL = 64U - shR;
            // Stop while at least 4 int16s remain after s64[j+1] so we never read past src + cnt.
            const uint64_t n64 = uint64_t(uint32_t((rem - 4) >> 2));
            uint64_t cur = s64[0];
            for (uint64_t j = 0; j < n64; ++j) {
                const uint64_t nxt = s64[j + 1];
                d64[j] = (cur >> shR) | (nxt << shL);
                cur = nxt;
            }
            i += int32_t(n64 << 2);
        }
    }
    while (i < cnt) {
        dst[i] = src[i];
        ++i;
    }
}

class Resolver {
public:
    __aicore__ inline Resolver() = default;

    template <typename TilingPtrT>
    __aicore__ inline void Init(
        uint64_t pLogical, uint64_t pRequests, uint64_t pStates,
        uint64_t pSource, uint64_t pResident, uint64_t pHotTable,
        uint64_t pTags, uint64_t pLru, uint64_t pPhysical,
        uint64_t pAttention, uint64_t pResolved, uint64_t pCounts,
        uint64_t pSwapHost, uint64_t pSwapDevice, uint64_t pSwapCounts,
        uint64_t pMissMask, uint64_t pErrors, uint64_t pValidRows,
        uint64_t pWorkspace, TilingPtrT t)
    {
        d.pLogical = pLogical;
        d.pRequests = pRequests;
        d.pStates = pStates;
        d.pSource = pSource;
        d.pResident = pResident;
        d.pHotTable = pHotTable;
        d.pTags = pTags;
        d.pLru = pLru;
        d.pPhysical = pPhysical;
        d.pAttention = pAttention;
        d.pResolved = pResolved;
        d.pCounts = pCounts;
        d.pSwapHost = pSwapHost;
        d.pSwapDevice = pSwapDevice;
        d.pSwapCounts = pSwapCounts;
        d.pMissMask = pMissMask;
        d.pErrors = pErrors;
        d.pValidRows = pValidRows;
        d.pWorkspace = pWorkspace;
        d.logicalStride = static_cast<int64_t>(t->logicalStride);
        d.sourceStride = static_cast<int64_t>(t->sourceStride);
        d.residentStride = static_cast<int64_t>(t->residentStride);
        d.hotTableStride = static_cast<int64_t>(t->hotTableStride);
        d.attentionStride = static_cast<int64_t>(t->attentionStride);
        d.attentionBlockStride = static_cast<int64_t>(t->attentionBlockStride);
        d.countsStride = static_cast<int64_t>(t->countsStride);
        d.hostRows = static_cast<int64_t>(t->hostRows);
        d.sourceColumns = static_cast<int64_t>(t->sourceColumns);
        d.residentColumns = static_cast<int64_t>(t->residentColumns);
        d.residentNullBlock = static_cast<int64_t>(t->residentNullBlock);
        d.maxUnionRows = static_cast<int64_t>(t->maxUnionRows);
        d.attentionCapacity = static_cast<int64_t>(t->attentionCapacity);
        d.coopGroupStrideBytes = t->coopGroupStrideBytes;
        rows = static_cast<int32_t>(t->rows);
        topk = static_cast<int32_t>(t->topk);
        hot = static_cast<int32_t>(t->hotSlots);
        hashSize = static_cast<int32_t>(t->hashSize);
        d.rows = rows;
        d.topk = topk;
        d.hotSlots = hot;
        d.stateIndexCount = static_cast<int32_t>(t->stateIndexCount);
        d.tagRows = static_cast<int32_t>(t->tagRows);
        d.sourceRows = static_cast<int32_t>(t->sourceRows);
        d.sourceBlockSize = static_cast<int32_t>(t->sourceBlockSize);
        d.residentRows = static_cast<int32_t>(t->residentRows);
        d.residentBlockSize = static_cast<int32_t>(t->residentBlockSize);
        d.hotBlockSize = static_cast<int32_t>(t->hotBlockSize);
        d.hashSize = hashSize;
        d.byteMissMask = static_cast<int32_t>(t->byteMissMask);
        d.coopEnabled = static_cast<int32_t>(t->coopEnabled);
        d.usedCoreNum = static_cast<int32_t>(t->usedCoreNum);
        d.ubBytes = t->ubBytes;
        permWords = int32_t(resolver_arch22_perm_words(uint64_t(hot)));
        valuesBytes = int32_t(resolver_arch22_values_bytes(uint64_t(hot), uint64_t(hashSize)));
        const uint32_t keysBytes = uint32_t(resolver_arch22_align(uint64_t(hashSize) * sizeof(int32_t)));
        constexpr uint32_t ioBytes = uint32_t(2 * kTile * sizeof(int32_t));
        const uint32_t fixedBytes = keysBytes + uint32_t(valuesBytes) + ioBytes + uint32_t(kResolverDescriptorBytes);
        const uint32_t legacyOrdBytes = uint32_t(resolver_arch22_order_words(uint64_t(hot)) * sizeof(int32_t));
        const uint32_t minUbBudget = fixedBytes + legacyOrdBytes;
        const uint32_t ubBudget = (d.ubBytes >= minUbBudget) ? d.ubBytes : minUbBudget;
        const uint32_t workBytes = ubBudget > fixedBytes ? ((ubBudget - fixedBytes) & ~31U) : 0U;
        workWords = int32_t(workBytes / sizeof(int32_t));
        valuesAddr = keysBytes;
        ioAddr = valuesAddr + uint32_t(valuesBytes);
        workAddr = ioAddr + ioBytes;
        ConfigureWorkSlice(int32_t(resolver_arch22_order_words(uint64_t(hot))));
        useVecHash = (uint64_t(d.hostRows) <= kResolverFp32ExactLimit) && hashSize >= 2 &&
                     hashSize <= int32_t(kResolverArch22MaxHashSize);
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
        return d.pRequests ? Read<int32_t>(d.pRequests, row) : row;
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
        if (d.pSource) {
            const uint64_t reqTable = d.pSource;
            const uint64_t stateTable = d.pResident;
            const int64_t reqStride = d.sourceStride;
            const int64_t stateStride = d.residentStride;
            const int32_t tokenSpan = d.sourceBlockSize;
            const int32_t residentSpan = d.residentBlockSize;
            int32_t col = token >= 0 ? token / tokenSpan : -1;
            bool valid = token >= 0 && request >= 0 && request < d.sourceRows && col < d.sourceColumns;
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
                    host = (host64 >= 0 && host64 < int64_t(d.hostRows)) ? int32_t(host64) : -1;
                } else {
                    host = -1;
                }
            } else {
                host = -1;
            }
            if (stateTable) {
                col = token >= 0 ? token / residentSpan : -1;
                valid = token >= 0 && state >= 0 && state < d.residentRows && col < d.residentColumns;
                if (valid) {
                    int32_t resident;
                    if (col == stCol) {
                        resident = stPage;
                    } else {
                        resident = Read<int32_t>(stateTable, int64_t(state) * stateStride + col);
                        stCol = col;
                        stPage = resident;
                    }
                    if (resident >= 0 && int64_t(resident) != int64_t(d.residentNullBlock)) {
                        const int64_t dev64 = int64_t(resident) * int64_t(residentSpan) + int64_t(token % residentSpan);
                        device = (dev64 >= 0 && dev64 <= int64_t(INT32_MAX)) ? int32_t(dev64) : -1;
                    } else {
                        device = -1;
                    }
                }
            }
        }
        if (host < 0 || int64_t(host) >= int64_t(d.hostRows)) host = -1;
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
        auto *kU32 = reinterpret_cast<const __ubuf__ uint32_t *>(keysPtr);
        const uint32_t uHost = uint32_t(host);
        constexpr uint32_t kEmpty = 0xFFFFFFFFU;
        if (isPow2Hash) {
            const uint64_t mask = uint64_t(hashMask);
            uint64_t hu = uint64_t(uint32_t(h));
            uint64_t rem = mask + 1ULL;
            do {
                const uint32_t key = kU32[hu];
                if (key == uHost) return int32_t(hu);
                if (key == kEmpty) return -1;
                hu = (hu + 1ULL) & mask;
            } while (--rem);
            return -1;
        }
        const uint64_t size64 = uint64_t(uint32_t(size));
        uint64_t hu = uint64_t(uint32_t(h));
        for (uint64_t probe = 0; probe < size64; ++probe) {
            const uint32_t key = kU32[hu];
            if (key == uHost) return int32_t(hu);
            if (key == kEmpty) return -1;
            if (++hu == size64) hu = 0;
        }
        return -1;
    }

    // In-place 4x software-pipelined batch insert on h0Ptr (updates h0Ptr[i] ONLY on collisions ->
    // zero output UB stores on the ~94% collision-free Row 0 fast path!).
    __aicore__ inline void ComputeHashVec(
        const LocalTensor<int32_t> &h0, const LocalTensor<int32_t> &safeHost,
        const LocalTensor<int32_t> &tA, const LocalTensor<int32_t> &tB, int32_t n) const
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
        const LocalTensor<int32_t> &hostOut,
        const LocalTensor<int32_t> &devOut,
        const LocalTensor<int32_t> &srcPages,
        const LocalTensor<int32_t> &resPages,
        const LocalTensor<int32_t> &colByte,
        const LocalTensor<int32_t> &offset,
        const LocalTensor<int32_t> &lower,
        const LocalTensor<float> &floats,
        const LocalTensor<uint8_t> &vHostMask,
        const LocalTensor<uint8_t> &vMask,
        const LocalTensor<uint8_t> &vTmpMask,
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
        const LocalTensor<int32_t> &tSafe,
        const LocalTensor<int32_t> &tA,
        const LocalTensor<int32_t> &tB,
        const LocalTensor<int32_t> &tH0,
        const LocalTensor<int32_t> &tK0,
        const LocalTensor<int32_t> &tH1,
        const LocalTensor<int32_t> &tTmp1,
        const LocalTensor<int32_t> &tTmp2,
        const LocalTensor<float> &floats,
        const LocalTensor<float> &fSafe,
        const LocalTensor<int32_t> &zeros,
        const LocalTensor<uint8_t> &vCold,
        const LocalTensor<uint8_t> &vHit0,
        const LocalTensor<uint8_t> &vMiss0,
        const LocalTensor<uint8_t> &vTmpM,
        const GatherMaskParams &params,
        int32_t n)
    {
        auto keys = KeysT();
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
        const LocalTensor<int32_t> &tSafe,
        const LocalTensor<int32_t> &tA,
        const LocalTensor<int32_t> &tB,
        const LocalTensor<int32_t> &tH0,
        const LocalTensor<int32_t> &tK0,
        const LocalTensor<int32_t> &tH1,
        const LocalTensor<int32_t> &tTmp1,
        const LocalTensor<int32_t> &collOutBuf,
        const LocalTensor<float> &floats,
        const LocalTensor<float> &fSafe,
        const LocalTensor<int32_t> &tZeros,
        const LocalTensor<uint8_t> &vPosMask,
        const LocalTensor<uint8_t> &vExact0,
        const LocalTensor<uint8_t> &vColl0,
        const LocalTensor<uint8_t> &vExact1,
        const LocalTensor<uint8_t> &vColl1,
        const LocalTensor<uint8_t> &vTmpMask,
        const GatherMaskParams &gParams,
        int32_t n)
    {
        auto keys = KeysT();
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
        const LocalTensor<int16_t> &curLru,
        const LocalTensor<uint16_t> &hitBitmap16,
        const LocalTensor<uint16_t> &bitLut16,
        const LocalTensor<int32_t> &slot32,
        const LocalTensor<int32_t> &tmp32,
        const LocalTensor<int32_t> &byteOff,
        const LocalTensor<float> &slotF,
        const LocalTensor<uint16_t> &w16,
        const LocalTensor<uint16_t> &b16,
        const LocalTensor<uint16_t> &hitOut16,
        const LocalTensor<uint16_t> &missOut16,
        const LocalTensor<int16_t> &minV,
        const LocalTensor<int16_t> &maxV,
        const LocalTensor<uint8_t> &hitMask,
        const LocalTensor<uint8_t> &missMask,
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
        const LocalTensor<int16_t> &minV,
        const LocalTensor<int16_t> &maxV,
        const LocalTensor<float> &slotF,
        const LocalTensor<int32_t> &work32)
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
        const LocalTensor<int32_t> &outBuf,
        const LocalTensor<int32_t> &curDev,
        const LocalTensor<int32_t> &pageBuf,
        const LocalTensor<int32_t> &mappedBuf,
        const LocalTensor<int32_t> &scratch,
        const LocalTensor<int32_t> &zeros,
        const LocalTensor<int32_t> &minusOne,
        const LocalTensor<uint8_t> &vMask,
        const LocalTensor<uint8_t> &vCapMask,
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
        auto keys = KeysT();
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
        const int32_t blockSpan = d.hotBlockSize;
        if (!d.pHotTable || request < 0 || blockSpan <= 0) return;
        const int32_t hotBlocks = (hot + blockSpan - 1) / blockSpan;
        if (hotBlocks <= 0 || hotBlocks > kTile || hotBlocks > d.hotTableStride) return;
        GlobalTensor<int32_t> blkG;
        blkG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pHotTable));
        Sync<HardEvent::S_MTE2>();
        DataCopyPad(cache, blkG[int64_t(request) * d.hotTableStride],
                    DataCopyExtParams{1, uint32_t(hotBlocks * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        hotBlkCacheAddr = uint32_t(cache.GetPhyAddr());
        hotBlkCached = true;
    }

    __aicore__ inline int32_t Physical(int32_t slot)
    {
        const int32_t blockSpan = d.hotBlockSize;
        if (hotBlkCached) {
            if (blockSpan == 128) {
                return MakeUbPtr<int32_t>(hotBlkCacheAddr)[slot >> 7] * 128 + (slot & 127);
            }
            return MakeUbPtr<int32_t>(hotBlkCacheAddr)[slot / blockSpan] * blockSpan + (slot % blockSpan);
        }
        const int32_t col = slot / blockSpan;
        int32_t block;
        if (col == blkCol) {
            block = blkPage;
        } else {
            block = Read<int32_t>(d.pHotTable, int64_t(request) * d.hotTableStride + col);
            blkCol = col;
            blkPage = block;
        }
        return block * blockSpan + slot % blockSpan;
    }

    __aicore__ inline void Scalar(uint64_t address, int64_t index, int32_t value)
    {
        auto io = IoT();
        io.SetValue(0, value);
        Store(address, index, io, 1);
    }

    // Persist mutated hot tags directly via batched 4-byte MTE3 stores so the
    // full hot-tag row does not need to stay resident in UB.
    __aicore__ inline void FlushTags(GlobalTensor<int32_t> &globalTags, LocalTensor<int32_t> &tagStage,
                                     const int32_t *tagSlots, int32_t &tagCount)
    {
        if (!d.pTags || !tagCount) {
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
        if (!d.pTags || !tagCount) {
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

    __aicore__ __attribute__((noinline)) bool PublishResident(bool allowMixed = false)
    {
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
        auto io = IoT();
        // Reuse the union scratch before constructing any hash/LRU state.
        // Restrict geometry so all vector integer/fp32 conversions are exact;
        // the general union path retains the full ABI outside this fast path.
        const int32_t cols = d.sourceColumns;
        const int32_t mappedBase = 10 * kTile;
        const int32_t coldBase = mappedBase + (cols + 7) / 8 * 8;
        const int32_t neededOrderWords = allowMixed ? coldBase + cols : mappedBase + cols;
        if (!d.pSource || !d.pResident || request < 0 || request >= d.sourceRows ||
            state >= d.residentRows || cols <= 0 || cols > kMaxResidentColumns || cols != d.residentColumns ||
            cols > hashSize || cols * int32_t(sizeof(int32_t)) > valuesBytes ||
            neededOrderWords > orderWords || topk < kTile || topk % kTile ||
            d.sourceBlockSize != 128 || d.residentBlockSize != 128 || d.hotBlockSize != 128) return false;
        auto residentValues = MakeUbTensor<int32_t>(valuesAddr, uint32_t(valuesBytes >> 2));
        auto mappedTable = order[mappedBase];
        auto coldPages = order[allowMixed ? coldBase : mappedBase].ReinterpretCast<float>();
        GlobalTensor<int32_t> source, resident, logical;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pSource));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pResident));
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pLogical));
        DataCopyPad(keys, source[int64_t(request) * d.sourceStride],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(residentValues, resident[int64_t(state) * d.residentStride],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        bool hasCold = false;
        for (int32_t col = 0; col < cols; ++col) {
            int32_t hostPage = keys.GetValue(col), devicePage = residentValues.GetValue(col);
            int64_t host = int64_t(hostPage) * 128;
            if (hostPage <= 0 || host >= int64_t(d.hostRows)) host = -128;
            else if (host + 127 >= int64_t(d.hostRows)) return false;
            int64_t device = devicePage >= 0 && devicePage != int64_t(d.residentNullBlock)
                ? int64_t(devicePage) * 128 : -128;
            const bool cold = host >= 0 && device < 0;
            if (cold && !allowMixed) return false;
            hasCold |= cold;
            if (allowMixed) coldPages.SetValue(col, cold ? 1.0f : 0.0f);
            int64_t mapped = device < 0 ? -128 : int64_t(devicePage) * d.attentionBlockStride;
            if (device > INT32_MAX - 127 || mapped > INT32_MAX - 127) return false;
            if (d.attentionCapacity && mapped >= 0) {
                if (mapped >= int64_t(d.attentionCapacity)) mapped = -128;
                else if (mapped + 127 >= int64_t(d.attentionCapacity)) return false;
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
        const bool compact = d.attentionCapacity != 0;
        if (hasCold) {
            // Only the request leader enters this path. Prove every live row
            // before publishing anything: a later row may require Hot/LRU
            // mutation and the fallback then owns the entire request output.
            for (int32_t row = first; row < end; ++row) {
                for (int32_t base = 0; base < topk; base += kTile) {
                    DataCopyPad(token, logical[int64_t(row) * d.logicalStride + base],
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
                DataCopyPad(token, logical[int64_t(row) * d.logicalStride + base],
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
                    if (kind == 2 && !d.pAttention) continue;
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
                        Store(d.pResolved, int64_t(row) * topk + base, result, n);
                    } else if (kind == 1) {
                        if (!compact) count += kept;
                        Store(d.pPhysical, int64_t(row) * topk + base, result, n);
                    } else if (compact) {
                        Store(d.pAttention, int64_t(row) * d.attentionStride + compactCount,
                              packed ? io : result, kept);
                        compactCount += kept;
                    } else {
                        Store(d.pAttention, int64_t(row) * d.attentionStride + base, result, n);
                    }
                    Sync<HardEvent::S_V>();
                }
                if (d.pMissMask) {
                    Sync<HardEvent::V_S>();
                    Store(d.pMissMask, (int64_t(row) * topk + base) * (d.byteMissMask ? 1 : 4),
                          zeros.ReinterpretCast<uint8_t>(), n * (d.byteMissMask ? 1 : 4));
                }
                Sync<HardEvent::V_MTE2>();
            }
            Sync<HardEvent::V_S>();
            if (compact) {
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    Store(d.pAttention, int64_t(row) * d.attentionStride + base, lower,
                          topk - base < kTile ? topk - base : kTile);
                }
                count = compactCount;
            }
            Scalar(d.pCounts, int64_t(row) * d.countsStride, count);
            Scalar(d.pSwapCounts, row, 0);
            Store(d.pErrors, int64_t(row) * 8, zeros, 8);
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
        auto order = OrderT();
        GlobalTensor<int32_t> source, resident;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pSource));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pResident));
        auto srcPages = order[kPageBase];
        auto resPages = order[kPageBase + windowColumns];
        DataCopyPad(srcPages, source[int64_t(request) * d.sourceStride + windowOffset],
                    DataCopyExtParams{1, uint32_t(validColumns * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(resPages, resident[int64_t(state) * d.residentStride + windowOffset],
                    DataCopyExtParams{1, uint32_t(validColumns * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
    }

    // Everything about a token tile that does not depend on the page window: the
    // clamped token, its page column and offset, and the token-range mask. The
    // window loop reuses all of it, so a wide table only repeats the gathers.
    __aicore__ inline void LoadTile(int32_t row, int32_t base, int32_t n)
    {
        auto values = ValuesT();
        auto order = OrderT();
        const int32_t cols = d.sourceColumns;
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
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pLogical));
        DataCopyPad(token, logical[int64_t(row) * d.logicalStride + base],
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
        auto order = OrderT();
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
        const int32_t hostRowsLim = int32_t(d.hostRows);
        const int32_t maxSrcPage = hostRowsLim > 0 ? int32_t((int64_t(hostRowsLim) + 127) / 128) : 0;
        TranslateBlock128TileVec(
            hostW, devW, srcPages, resPages, colByte, offset, lower, floats,
            vHostMask, vMask, vPageMask, hostRowsLim, maxSrcPage, int32_t(d.residentNullBlock), n);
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
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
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
            const int32_t remaining = int32_t(d.sourceColumns) - windowOffset;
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
            Store(d.pResolved, int64_t(row) * topk + base, host, n);
            Store(d.pAttention, int64_t(row) * int64_t(d.attentionStride) + base, device, n);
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
            Store(d.pPhysical, int64_t(row) * topk + base, stage, n);
        } else {
            // Staging reuses the device output buffer: cold host or -1.
            Select(stage.ReinterpretCast<float>(), vMask, host.ReinterpretCast<float>(),
                   lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_S>();
            Store(d.pPhysical, int64_t(row) * topk + base, stage, n);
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
        auto io = IoT();
        const int32_t block = GetBlockIdx();
        if (block >= validRows) {
            first = block;
            end = block + 1;
            return block < rows;
        }
        GlobalTensor<int32_t> table;
        table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pRequests));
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
        if (d.pStates) {
            state = request >= 0 && request < d.stateIndexCount ? Read<int32_t>(d.pStates, request) : -1;
        }
        return state >= 0 && state < d.tagRows && row < validRows;
    }

    // Vectorized emit fed by the union pass' GM handoff. It reads the staging
    // row (cold host or -1) and the device row, patches the cold references with
    // their assigned slot, maps Attention and writes both back. No page table is
    // needed here, so this works for any table width.
    __aicore__ inline void EmitHandoff(int32_t emitBase, int32_t maskBase, int32_t tagStageBase, bool deferTags)
    {
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
        auto extra = ExtraT();
        auto io = IoT();
        const bool compact = d.attentionCapacity != 0;
        const int64_t attentionCapacity = d.attentionCapacity;
        const int32_t gap = int32_t(d.attentionBlockStride);
        const int64_t attentionStride = d.attentionStride;
        const uint64_t deviceOut = d.pPhysical;
        const uint64_t stagingBase = d.pPhysical;
        const uint64_t deviceIn = d.pAttention;
        const uint64_t attentionOut = d.pAttention;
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
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pTags));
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
                const bool fastBlk128 = hotBlkCached && d.hotBlockSize == 128;
                auto *blkPtr = MakeUbPtr<int32_t>(hotBlkCacheAddr);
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
                        Store(d.pSwapHost, swapBase + rank - buffered, io, buffered);
                        Store(d.pSwapDevice, swapBase + rank - buffered, io[kTile], buffered);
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
            Store(d.pCounts, int64_t(row) * d.countsStride, rowOut, 1);
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            rowOut.SetValue(0, swaps);
            Store(d.pSwapCounts, row, rowOut, 1);
            for (int32_t i = 0; i < 8; ++i) rowOut.SetValue(i, 0);
            if (row == first) {
                rowOut.SetValue(0, error);
                rowOut.SetValue(1, error ? 0 : references - misses);
                rowOut.SetValue(2, error ? 0 : misses);
            }
            Store(d.pErrors, int64_t(row) * 8, rowOut, 8);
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

    // 4x software-pipelined in-place batch insert on outPtr (updates outPtr[i] ONLY on collisions ->
    // zero output UB stores on the ~94% collision-free Row 0 fast path!).
    // Uses kKeysAddr (0) and native 64-bit indices/counters on pow2 path to eliminate SIGNEXT and spills.
    __aicore__ __attribute__((noinline)) void BatchInsertOrderedDenseInPlace(
        const __ubuf__ int32_t * __restrict__ khPtr,
        __ubuf__ int32_t * __restrict__ outPtr,
        __ubuf__ int16_t * __restrict__ orderedPtr,
        int32_t n)
    {
        auto * __restrict__ keysPtr = MakeUbPtr<uint32_t>(kKeysAddr);
        uint64_t u = uint64_t(uint32_t(uniqueCold));
        int32_t err = error;
        const uint64_t mask = uint64_t(hashMask);
        const uint64_t n64 = uint64_t(uint32_t(n));
        uint64_t i = 0;
        if (isPow2Hash) {
            constexpr uint32_t kEmpty = 0xFFFFFFFFU;
            auto probePow2 = [&](uint32_t x, uint64_t h) __aicore__ -> int32_t {
                uint64_t rem = mask + 1ULL;
                do {
                    const uint32_t cur = keysPtr[h];
                    if (cur == x) return int32_t(h);
                    if (cur == kEmpty) {
                        keysPtr[h] = x;
                        orderedPtr[u++] = int16_t(h);
                        return int32_t(h);
                    }
                    h = (h + 1ULL) & mask;
                } while (--rem);
                return -1;
            };
            for (; i + 3ULL < n64; i += 4ULL) {
                const uint32_t x0 = uint32_t(khPtr[i]),     x1 = uint32_t(khPtr[i + 1]),
                               x2 = uint32_t(khPtr[i + 2]), x3 = uint32_t(khPtr[i + 3]);
                const uint64_t h0 = uint64_t(uint32_t(outPtr[i])),     h1 = uint64_t(uint32_t(outPtr[i + 1])),
                               h2 = uint64_t(uint32_t(outPtr[i + 2])), h3 = uint64_t(uint32_t(outPtr[i + 3]));
                const uint32_t k0 = keysPtr[h0], k1 = keysPtr[h1], k2 = keysPtr[h2], k3 = keysPtr[h3];
                if ((k0 & k1 & k2 & k3) == kEmpty &&
                    h0 != h1 && h0 != h2 && h0 != h3 &&
                    h1 != h2 && h1 != h3 && h2 != h3) {
                    keysPtr[h0] = x0; keysPtr[h1] = x1; keysPtr[h2] = x2; keysPtr[h3] = x3;
                    orderedPtr[u] = int16_t(h0); orderedPtr[u + 1] = int16_t(h1);
                    orderedPtr[u + 2] = int16_t(h2); orderedPtr[u + 3] = int16_t(h3);
                    u += 4ULL;
                    continue;
                }
                int32_t r0, r1, r2, r3;
                if (k0 == kEmpty) { keysPtr[h0] = x0; orderedPtr[u++] = int16_t(h0); r0 = int32_t(h0); }
                else if (k0 == x0) { r0 = int32_t(h0); }
                else { r0 = probePow2(x0, (h0 + 1ULL) & mask); outPtr[i] = r0; }

                if (h1 != uint64_t(uint32_t(r0))) {
                    if (k1 == kEmpty) { keysPtr[h1] = x1; orderedPtr[u++] = int16_t(h1); r1 = int32_t(h1); }
                    else if (k1 == x1) { r1 = int32_t(h1); }
                    else { r1 = probePow2(x1, (h1 + 1ULL) & mask); outPtr[i + 1] = r1; }
                } else {
                    r1 = probePow2(x1, h1);
                    if (uint64_t(uint32_t(r1)) != h1) outPtr[i + 1] = r1;
                }

                if (h2 != uint64_t(uint32_t(r0)) && h2 != uint64_t(uint32_t(r1))) {
                    if (k2 == kEmpty) { keysPtr[h2] = x2; orderedPtr[u++] = int16_t(h2); r2 = int32_t(h2); }
                    else if (k2 == x2) { r2 = int32_t(h2); }
                    else { r2 = probePow2(x2, (h2 + 1ULL) & mask); outPtr[i + 2] = r2; }
                } else {
                    r2 = probePow2(x2, h2);
                    if (uint64_t(uint32_t(r2)) != h2) outPtr[i + 2] = r2;
                }

                if (h3 != uint64_t(uint32_t(r0)) && h3 != uint64_t(uint32_t(r1)) && h3 != uint64_t(uint32_t(r2))) {
                    if (k3 == kEmpty) { keysPtr[h3] = x3; orderedPtr[u++] = int16_t(h3); r3 = int32_t(h3); }
                    else if (k3 == x3) { r3 = int32_t(h3); }
                    else { r3 = probePow2(x3, (h3 + 1ULL) & mask); outPtr[i + 3] = r3; }
                } else {
                    r3 = probePow2(x3, h3);
                    if (uint64_t(uint32_t(r3)) != h3) outPtr[i + 3] = r3;
                }

                if ((r0 | r1 | r2 | r3) < 0) err = -1;
            }
            for (; i < n64; ++i) {
                const uint64_t h0 = uint64_t(uint32_t(outPtr[i]));
                const int32_t r0 = probePow2(uint32_t(khPtr[i]), h0);
                if (uint64_t(uint32_t(r0)) != h0) outPtr[i] = r0;
                if (r0 < 0) err = -1;
            }
        } else {
            auto *keysI32 = MakeUbPtr<int32_t>(kKeysAddr);
            int32_t u32 = int32_t(u);
            const int32_t hSize = hashSize;
            for (int32_t j = int32_t(i); j < n; ++j) {
                const int32_t h0 = outPtr[j];
                const int32_t r0 = LookupInsertOrderedReg(khPtr[j], h0, keysI32, orderedPtr, hSize, u32);
                if (r0 != h0) outPtr[j] = r0;
                if (r0 < 0) err = -1;
            }
            u = uint64_t(uint32_t(u32));
        }
        uniqueCold = int32_t(u);
        error = err;
    }

    // 4x software-pipelined sparse insert (writes outPtr[kpPtr[i]] = h) with hoisted isPow2Hash.
    __aicore__ __attribute__((noinline)) void BatchInsertOrderedSparse(
        const __ubuf__ int32_t * __restrict__ khPtr,
        const __ubuf__ int32_t * __restrict__ kpPtr,
        const __ubuf__ int32_t * __restrict__ khsPtr,
        __ubuf__ int32_t * __restrict__ outPtr,
        __ubuf__ int16_t * __restrict__ orderedPtr,
        int32_t n)
    {
        auto * __restrict__ keysPtr = MakeUbPtr<uint32_t>(kKeysAddr);
        uint64_t u = uint64_t(uint32_t(uniqueCold));
        int32_t err = error;
        const uint64_t mask = uint64_t(hashMask);
        const uint64_t n64 = uint64_t(uint32_t(n));
        uint64_t i = 0;
        if (isPow2Hash) {
            constexpr uint32_t kEmpty = 0xFFFFFFFFU;
            auto probePow2 = [&](uint32_t x, uint64_t h) __aicore__ -> int32_t {
                uint64_t rem = mask + 1ULL;
                do {
                    const uint32_t cur = keysPtr[h];
                    if (cur == x) return int32_t(h);
                    if (cur == kEmpty) {
                        keysPtr[h] = x;
                        orderedPtr[u++] = int16_t(h);
                        return int32_t(h);
                    }
                    h = (h + 1ULL) & mask;
                } while (--rem);
                return -1;
            };
            for (; i + 3ULL < n64; i += 4ULL) {
                const uint32_t x0 = uint32_t(khPtr[i]),     x1 = uint32_t(khPtr[i + 1]),
                               x2 = uint32_t(khPtr[i + 2]), x3 = uint32_t(khPtr[i + 3]);
                const uint64_t h0 = uint64_t(uint32_t(khsPtr[i])),     h1 = uint64_t(uint32_t(khsPtr[i + 1])),
                               h2 = uint64_t(uint32_t(khsPtr[i + 2])), h3 = uint64_t(uint32_t(khsPtr[i + 3]));
                const uint32_t k0 = keysPtr[h0], k1 = keysPtr[h1], k2 = keysPtr[h2], k3 = keysPtr[h3];
                if ((k0 & k1 & k2 & k3) == kEmpty &&
                    h0 != h1 && h0 != h2 && h0 != h3 &&
                    h1 != h2 && h1 != h3 && h2 != h3) {
                    keysPtr[h0] = x0; keysPtr[h1] = x1; keysPtr[h2] = x2; keysPtr[h3] = x3;
                    orderedPtr[u] = int16_t(h0); orderedPtr[u + 1] = int16_t(h1);
                    orderedPtr[u + 2] = int16_t(h2); orderedPtr[u + 3] = int16_t(h3);
                    outPtr[kpPtr[i]] = int32_t(h0); outPtr[kpPtr[i + 1]] = int32_t(h1);
                    outPtr[kpPtr[i + 2]] = int32_t(h2); outPtr[kpPtr[i + 3]] = int32_t(h3);
                    u += 4ULL;
                    continue;
                }
                int32_t r0, r1, r2, r3;
                if (k0 == kEmpty) { keysPtr[h0] = x0; orderedPtr[u++] = int16_t(h0); r0 = int32_t(h0); }
                else if (k0 == x0) { r0 = int32_t(h0); }
                else { r0 = probePow2(x0, (h0 + 1ULL) & mask); }

                if (h1 != uint64_t(uint32_t(r0))) {
                    if (k1 == kEmpty) { keysPtr[h1] = x1; orderedPtr[u++] = int16_t(h1); r1 = int32_t(h1); }
                    else if (k1 == x1) { r1 = int32_t(h1); }
                    else { r1 = probePow2(x1, (h1 + 1ULL) & mask); }
                } else {
                    r1 = probePow2(x1, h1);
                }

                if (h2 != uint64_t(uint32_t(r0)) && h2 != uint64_t(uint32_t(r1))) {
                    if (k2 == kEmpty) { keysPtr[h2] = x2; orderedPtr[u++] = int16_t(h2); r2 = int32_t(h2); }
                    else if (k2 == x2) { r2 = int32_t(h2); }
                    else { r2 = probePow2(x2, (h2 + 1ULL) & mask); }
                } else {
                    r2 = probePow2(x2, h2);
                }

                if (h3 != uint64_t(uint32_t(r0)) && h3 != uint64_t(uint32_t(r1)) && h3 != uint64_t(uint32_t(r2))) {
                    if (k3 == kEmpty) { keysPtr[h3] = x3; orderedPtr[u++] = int16_t(h3); r3 = int32_t(h3); }
                    else if (k3 == x3) { r3 = int32_t(h3); }
                    else { r3 = probePow2(x3, (h3 + 1ULL) & mask); }
                } else {
                    r3 = probePow2(x3, h3);
                }

                outPtr[kpPtr[i]] = r0; outPtr[kpPtr[i + 1]] = r1;
                outPtr[kpPtr[i + 2]] = r2; outPtr[kpPtr[i + 3]] = r3;
                if ((r0 | r1 | r2 | r3) < 0) err = -1;
            }
            for (; i < n64; ++i) {
                const int32_t r0 = probePow2(uint32_t(khPtr[i]), uint64_t(uint32_t(khsPtr[i])));
                if (r0 < 0) err = -1;
                outPtr[kpPtr[i]] = r0;
            }
        } else {
            auto *keysI32 = MakeUbPtr<int32_t>(kKeysAddr);
            int32_t u32 = int32_t(u);
            const int32_t hSize = hashSize;
            for (int32_t j = int32_t(i); j < n; ++j) {
                const int32_t r0 = LookupInsertOrderedReg(khPtr[j], khsPtr[j], keysI32, orderedPtr, hSize, u32);
                if (r0 < 0) err = -1;
                outPtr[kpPtr[j]] = r0;
            }
            u = uint64_t(uint32_t(u32));
        }
        uniqueCold = int32_t(u);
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
        constexpr uint32_t kAddr = kKeysAddr;
        const uint32_t vAddr = valuesAddr;
        const uint32_t iAddr = ioAddr;
        const int32_t locTopk = topk;
        auto values = MakeUbTensor<int16_t>(vAddr, uint32_t(valuesBytes >> 1));
        const bool compact = d.attentionCapacity != 0;
        const int64_t attentionCapacity = d.attentionCapacity;
        const int32_t gap = int32_t(d.attentionBlockStride);
        const int64_t attentionStride = d.attentionStride;
        const uint64_t countsPtr = d.pCounts;
        const int64_t countsStride = d.countsStride;
        const int32_t maxValidPage = compact
            ? int32_t((attentionCapacity + int64_t(gap) - 1) / int64_t(gap))
            : 0;
        constexpr int32_t eTile = int32_t(kResolverArch22VecChunk);
        constexpr uint32_t eTileB = uint32_t(eTile) * 4U;
        constexpr int32_t eMaskWords = int32_t(kResolverArch22VecMaskWords);
        static_assert(13 * eTile + 3 * eMaskWords <= int32_t(kResolverArch22CoopMinHashSize),
                      "CoopEmitRows keys[] scratch exceeds kResolverArch22CoopMinHashSize");

        // keys[] starts at compile-time constant UB offset 0 and is completely free during CoopEmitRows.
        constexpr uint32_t stageAddr0 = kAddr;
        constexpr uint32_t stageAddr1 = kAddr + 1U * eTileB;
        constexpr uint32_t devAddr0   = kAddr + 2U * eTileB;
        constexpr uint32_t devAddr1   = kAddr + 3U * eTileB;
        constexpr uint32_t resAddr0   = kAddr + 4U * eTileB;
        constexpr uint32_t resAddr1   = kAddr + 5U * eTileB;
        auto scratch5   = MakeUbTensor<int32_t>(kAddr + 6U * eTileB, eTile);
        auto coldPos5   = MakeUbTensor<int32_t>(kAddr + 7U * eTileB, eTile);
        auto coldHost5  = MakeUbTensor<int32_t>(kAddr + 8U * eTileB, eTile);
        auto minusTwo5  = MakeUbTensor<int32_t>(kAddr + 9U * eTileB, eTile);
        auto zeros5     = MakeUbTensor<int32_t>(kAddr + 10U * eTileB, eTile);
        auto minusOne5  = MakeUbTensor<int32_t>(kAddr + 11U * eTileB, eTile);
        auto blkTile    = MakeUbTensor<int32_t>(kAddr + 12U * eTileB, eTile);   // hot/128 <= 256 ints
        auto vMask5     = MakeUbTensor<uint8_t>(kAddr + 13U * eTileB, eMaskWords * 4U);
        auto vMissMask5 = MakeUbTensor<uint8_t>(kAddr + 13U * eTileB + uint32_t(eMaskWords) * 4U, eMaskWords * 4U);
        auto vCapMask5  = MakeUbTensor<uint8_t>(kAddr + 13U * eTileB + uint32_t(2 * eMaskWords) * 4U, eMaskWords * 4U);

        if (!allResidentFast) {
            PreloadHotBlocks(blkTile);
        }
        Duplicate(zeros5, int32_t(0), eTile);
        Duplicate(minusOne5, int32_t(-1), eTile);
        Duplicate(minusTwo5, int32_t(-2), eTile);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();

        auto physG = MakeGmTensor<int32_t>(d.pPhysical);
        auto attnG = MakeGmTensor<int32_t>(d.pAttention);

        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        const int32_t tilesPerRow = locTopk / eTile;

        for (int32_t row = rowStart; row < groupEnd; row += rowStep) {
            int32_t compactCount = 0;
            const int64_t rowTopkOff = int64_t(row) * locTopk;
            const int64_t rowAttnOff = int64_t(row) * attentionStride;

            if (!allResidentFast) {
                DataCopyPad(MakeUbTensor<int32_t>(stageAddr0, eTile), physG[rowTopkOff],
                            DataCopyExtParams{1, eTileB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            DataCopyPad(MakeUbTensor<int32_t>(devAddr0, eTile), attnG[rowAttnOff],
                        DataCopyExtParams{1, eTileB, 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (int32_t ti = 0; ti < tilesPerRow; ++ti) {
                const int32_t cur = ti & 1;
                const event_t inEvCur = cur ? EVENT_ID1 : EVENT_ID0;
                const event_t inEvNxt = cur ? EVENT_ID0 : EVENT_ID1;
                const event_t outEvCur = cur ? EVENT_ID3 : EVENT_ID2;
                const event_t outEvNxt = cur ? EVENT_ID2 : EVENT_ID3;
                const int32_t base = ti * eTile;

                if (ti + 1 < tilesPerRow) {
                    if (ti >= 1) WaitFlag<HardEvent::MTE3_MTE2>(outEvNxt);
                    const int32_t nb = base + eTile;
                    if (!allResidentFast) {
                        DataCopyPad(MakeUbTensor<int32_t>(cur ? stageAddr0 : stageAddr1, eTile), physG[rowTopkOff + nb],
                                    DataCopyExtParams{1, eTileB, 0, 0, 0},
                                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    }
                    DataCopyPad(MakeUbTensor<int32_t>(cur ? devAddr0 : devAddr1, eTile), attnG[rowAttnOff + nb],
                                DataCopyExtParams{1, eTileB, 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(inEvNxt);
                }

                WaitFlag<HardEvent::MTE2_V>(inEvCur);
                const LocalTensor<int32_t> curDev = MakeUbTensor<int32_t>(cur ? devAddr1 : devAddr0, eTile);
                const LocalTensor<int32_t> curRes = MakeUbTensor<int32_t>(cur ? resAddr1 : resAddr0, eTile);
                if (!allResidentFast) {
                    const LocalTensor<int32_t> curStage = MakeUbTensor<int32_t>(cur ? stageAddr1 : stageAddr0, eTile);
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

                if (ti >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(outEvCur);
                }
                const int32_t kept = MapAttentionTileVec(
                    curRes, curDev, coldPos5, coldHost5, scratch5, zeros5, minusOne5,
                    vMask5, vCapMask5, params, compact, gap, maxValidPage, int32_t(attentionCapacity), eTile);
                Sync<HardEvent::V_MTE3>();
                DataCopyPad(physG[rowTopkOff + base], curDev, DataCopyExtParams{1, eTileB, 0, 0, 0});
                if (compact) {
                    if (kept > 0) {
                        DataCopyPad(attnG[rowAttnOff + compactCount], curRes,
                                    DataCopyExtParams{1, uint32_t(kept * sizeof(int32_t)), 0, 0, 0});
                    }
                } else {
                    DataCopyPad(attnG[rowAttnOff + base], curRes, DataCopyExtParams{1, eTileB, 0, 0, 0});
                }
                compactCount += kept;
                if (ti + 1 == tilesPerRow && compact && compactCount < locTopk) {
                    for (int32_t fb = compactCount; fb < locTopk; fb += eTile) {
                        const int32_t fext = locTopk - fb < eTile ? locTopk - fb : eTile;
                        DataCopyPad(attnG[rowAttnOff + fb], minusOne5,
                                    DataCopyExtParams{1, uint32_t(fext * sizeof(int32_t)), 0, 0, 0});
                    }
                }
                SetFlag<HardEvent::MTE3_V>(outEvCur);
                if (ti + 2 < tilesPerRow) SetFlag<HardEvent::MTE3_MTE2>(outEvCur);
            }
            if (tilesPerRow >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            if (tilesPerRow >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            Sync<HardEvent::V_S>();
            // Write per-row counts, swap_counts, errors
            auto *rowOutPtr = MakeUbPtr<int32_t>(iAddr);
            rowOutPtr[0] = compactCount;
            int32_t sw = groupMisses - (row - groupFirst) * locTopk;
            sw = sw < 0 ? 0 : (sw > locTopk ? locTopk : sw);
            rowOutPtr[8] = sw;
            for (int32_t j = 0; j < 8; ++j) rowOutPtr[16 + j] = 0;
            if (row == groupFirst) {
                rowOutPtr[16 + 1] = groupRefs - groupMisses;
                rowOutPtr[16 + 2] = groupMisses;
            }
            Sync<HardEvent::S_MTE3>();
            if (countsPtr) {
                DataCopyPad(MakeGmTensor<int32_t>(countsPtr)[int64_t(row) * countsStride],
                            MakeUbTensor<int32_t>(iAddr, 8),
                            DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            }
            DataCopyPad(MakeGmTensor<int32_t>(d.pSwapCounts)[row],
                        MakeUbTensor<int32_t>(iAddr + 8U * 4U, 8),
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            DataCopyPad(MakeGmTensor<int32_t>(d.pErrors)[int64_t(row) * 8],
                        MakeUbTensor<int32_t>(iAddr + 16U * 4U, 8),
                        DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
            Sync<HardEvent::S_MTE2>();
        }
    }

    __aicore__ inline void WriteAlignedU16(
        GlobalTensor<int16_t> &dstG, int64_t dstOff,
        LocalTensor<int16_t> &srcBuf, int32_t srcOff, int32_t len)
    {
        auto io = IoT();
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

    __aicore__ __attribute__((noinline)) void CoopLoadEvictSlices(
        LocalTensor<int16_t> &evDst,
        uint64_t wsP3EvictAddr,
        const int32_t *p3EvCnt, int32_t p3W, int32_t totalLruChunks)
    {
        if (misses <= 0) return;
        auto wsP3EvictG = MakeGmTensor<int16_t>(wsP3EvictAddr);
        if (misses <= p3EvCnt[0]) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(evDst, wsP3EvictG[0],
                        DataCopyExtParams{1, uint32_t(misses * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            return;
        }
        const uint32_t stgAddr = ioAddr + 256U * 4U;
        auto *dstPtr = reinterpret_cast<__ubuf__ int16_t *>(evDst.GetPhyAddr());
        auto stg16 = MakeUbTensor<int16_t>(stgAddr, 512);
        auto *stgPtr = MakeUbPtr<const int16_t>(stgAddr);
        int32_t collected = 0;
        for (int32_t w = 0; w < p3W && collected < misses; ++w) {
            const int32_t eW = p3EvCnt[w];
            if (eW <= 0) continue;
            const int32_t take = (misses - collected) < eW ? (misses - collected) : eW;
            const int64_t wsSliceBase = int64_t((w * totalLruChunks) / p3W) * 512;
            for (int32_t off = 0; off < take; off += 512) {
                const int32_t n = take - off < 512 ? take - off : 512;
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(stg16, wsP3EvictG[wsSliceBase + off],
                            DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                CopyInt16Fast(dstPtr + collected, stgPtr, n);
                collected += n;
            }
        }
    }

    // Slow-path multi-window page-table translation for wide tables (p1Cols > winCap, e.g. 2M/3M+).
    // Split out of TranslateTiles512Vec so the hot single-window path has half the code size and
    // minimal register spills.
    __aicore__ __attribute__((noinline)) int32_t TranslateTiles512MultiWindow(
        int32_t tStart, int32_t tEnd, int32_t p1Cols, int32_t winCap)
    {
        constexpr int32_t p1Tile = int32_t(kResolverArch22VecChunk);
        constexpr int32_t p1MaskHalf = p1Tile / 16;
        constexpr int32_t p1MaskWords = int32_t(kResolverArch22VecMaskWords);
        constexpr uint32_t p1TileB = uint32_t(p1Tile) * 4U;
        const uint32_t oAddr = orderAddr;
        const uint32_t eAddr = extraAddr;
        const int32_t locTopk = topk;
        const int32_t locFirst = first;
        const int32_t tilesPerRow = locTopk / p1Tile;
        const int32_t myTiles = tEnd - tStart;

        auto srcPages  = MakeUbTensor<int32_t>(valuesAddr, uint32_t(valuesBytes >> 2));
        auto resPages  = MakeUbTensor<int32_t>(kKeysAddr, uint32_t(hashSize));
        auto vHostMask = MakeUbTensor<uint8_t>(eAddr + 0U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vValidH   = MakeUbTensor<uint8_t>(eAddr + 1U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vValidD   = MakeUbTensor<uint8_t>(eAddr + 2U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vCold     = MakeUbTensor<uint8_t>(eAddr + 3U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vInWin    = MakeUbTensor<uint8_t>(eAddr + 4U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vTmpM     = MakeUbTensor<uint8_t>(eAddr + 6U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto tmpHost   = MakeUbTensor<int32_t>(eAddr + 128U * 4U, p1Tile);
        auto tmpDev    = MakeUbTensor<int32_t>(eAddr + 640U * 4U, p1Tile);
        auto colVec    = MakeUbTensor<int32_t>(eAddr + 1152U * 4U, p1Tile);
        auto winUpper  = MakeUbTensor<int32_t>(eAddr + 1664U * 4U, p1Tile);
        auto maxColV   = MakeUbTensor<int32_t>(eAddr + 2176U * 4U, p1Tile);
        auto redWork   = MakeUbTensor<float>(eAddr + 2688U * 4U, p1Tile);

        const uint32_t tokAddr0   = oAddr + 0U * p1TileB;
        const uint32_t tokAddr1   = oAddr + 1U * p1TileB;
        const uint32_t hostAddr0  = oAddr + 2U * p1TileB;
        const uint32_t hostAddr1  = oAddr + 3U * p1TileB;
        const uint32_t devAddr0   = oAddr + 4U * p1TileB;
        const uint32_t devAddr1   = oAddr + 5U * p1TileB;
        const uint32_t stageAddr0 = oAddr + 6U * p1TileB;
        const uint32_t stageAddr1 = oAddr + 7U * p1TileB;
        auto lower5 = MakeUbTensor<int32_t>(oAddr + 8U * p1TileB, p1Tile);
        auto upper5 = MakeUbTensor<int32_t>(oAddr + 9U * p1TileB, p1Tile);
        auto zeros5 = MakeUbTensor<int32_t>(oAddr + 10U * p1TileB, p1Tile);
        auto w0     = MakeUbTensor<int32_t>(oAddr + 11U * p1TileB, p1Tile);
        auto w1     = MakeUbTensor<int32_t>(oAddr + 12U * p1TileB, p1Tile);
        auto w2     = MakeUbTensor<int32_t>(oAddr + 13U * p1TileB, p1Tile);
        auto w5     = MakeUbTensor<int32_t>(oAddr + 14U * p1TileB, p1Tile);
        auto floats = MakeUbTensor<float>(oAddr + 15U * p1TileB, p1Tile);

        auto logicalG = MakeGmTensor<int32_t>(d.pLogical);
        auto srcPageG = MakeGmTensor<int32_t>(d.pSource);
        auto resPageG = MakeGmTensor<int32_t>(d.pResident);
        auto stageG   = MakeGmTensor<int32_t>(d.pPhysical);
        auto devG     = MakeGmTensor<int32_t>(d.pAttention);
        auto hostG    = MakeGmTensor<int32_t>(d.pResolved);

        const int64_t logicalStride = d.logicalStride;
        const int64_t devStride = d.attentionStride;
        const int32_t hostRowsLim = int32_t(d.hostRows);
        const int32_t maxSrcPage = hostRowsLim > 0 ? int32_t((int64_t(hostRowsLim) + 127) / 128) : 0;
        const int32_t nullBlock = int32_t(d.residentNullBlock);

        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        Duplicate(winUpper, winCap - 1, p1Tile);
        Duplicate(maxColV, int32_t(-1), p1Tile);
        PipeBarrier<PIPE_V>();

        int32_t coldCnt = 0;
        int32_t row = locFirst + tStart / tilesPerRow;
        int32_t colTile = tStart % tilesPerRow;
        Sync<HardEvent::V_MTE2>();
        DataCopyPad(MakeUbTensor<int32_t>(tokAddr0, p1Tile),
                    logicalG[int64_t(row) * logicalStride + colTile * p1Tile],
                    DataCopyExtParams{1, p1TileB, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t ti = 0; ti < myTiles; ++ti) {
            const int32_t cur = ti & 1;
            const event_t inEvCur = cur ? EVENT_ID1 : EVENT_ID0;
            const event_t inEvNxt = cur ? EVENT_ID0 : EVENT_ID1;
            const event_t outEvCur = cur ? EVENT_ID3 : EVENT_ID2;
            const int32_t base = colTile * p1Tile;
            int32_t nRow = row;
            int32_t nColTile = colTile + 1;
            if (nColTile == tilesPerRow) {
                nColTile = 0;
                ++nRow;
            }

            if (ti + 1 < myTiles) {
                if (ti >= 1) WaitFlag<HardEvent::V_MTE2>(inEvNxt);
                DataCopyPad(MakeUbTensor<int32_t>(cur ? tokAddr0 : tokAddr1, p1Tile),
                            logicalG[int64_t(nRow) * logicalStride + nColTile * p1Tile],
                            DataCopyExtParams{1, p1TileB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(inEvNxt);
            }
            WaitFlag<HardEvent::MTE2_V>(inEvCur);
            const LocalTensor<int32_t> curTok   = MakeUbTensor<int32_t>(cur ? tokAddr1 : tokAddr0, p1Tile);
            const LocalTensor<int32_t> curHost  = MakeUbTensor<int32_t>(cur ? hostAddr1 : hostAddr0, p1Tile);
            const LocalTensor<int32_t> curDev   = MakeUbTensor<int32_t>(cur ? devAddr1 : devAddr0, p1Tile);
            const LocalTensor<int32_t> curStage = MakeUbTensor<int32_t>(cur ? stageAddr1 : stageAddr0, p1Tile);

            Max(w0, curTok, zeros5, p1Tile);
            Min(w1, curTok, upper5, p1Tile);
            PipeBarrier<PIPE_V>();
            Sub(w2, curTok, w0, p1Tile);
            Sub(w1, curTok, w1, p1Tile);
            PipeBarrier<PIPE_V>();
            Or(w2.ReinterpretCast<uint16_t>(), w2.ReinterpretCast<uint16_t>(),
               w1.ReinterpretCast<uint16_t>(), p1Tile * 2);
            PipeBarrier<PIPE_V>();
            Cast(floats, w2, RoundMode::CAST_NONE, p1Tile);
            Min(w0, w0, upper5, p1Tile);
            PipeBarrier<PIPE_V>();
            CompareScalar(vHostMask, floats, 0.0f, CMPMODE::EQ, p1Tile);
            ShiftRight(colVec.ReinterpretCast<uint32_t>(), w0.ReinterpretCast<uint32_t>(), uint32_t(7), p1Tile);
            PipeBarrier<PIPE_V>();
            ShiftLeft(w2.ReinterpretCast<uint32_t>(), colVec.ReinterpretCast<uint32_t>(), uint32_t(7), p1Tile);
            PipeBarrier<PIPE_V>();
            Sub(w2, w0, w2, p1Tile);
            if (ti + 2 < myTiles) SetFlag<HardEvent::V_MTE2>(inEvCur);

            // Track maximum valid column across myTiles (int32 exact).
            Select(tmpHost.ReinterpretCast<float>(), vHostMask, colVec.ReinterpretCast<float>(),
                   lower5.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, p1Tile);
            PipeBarrier<PIPE_V>();
            Max(maxColV, maxColV, tmpHost, p1Tile);

            // vInWin = vHostMask && (colVec <= winCap - 1); w1 = clamped(colVec, 0..winCap-1) << 2.
            Min(w1, colVec, winUpper, p1Tile);
            PipeBarrier<PIPE_V>();
            Sub(w5, colVec, w1, p1Tile);
            PipeBarrier<PIPE_V>();
            Cast(floats, w5, RoundMode::CAST_NONE, p1Tile);
            ShiftLeft(w1.ReinterpretCast<uint32_t>(), w1.ReinterpretCast<uint32_t>(), uint32_t(2), p1Tile);
            PipeBarrier<PIPE_V>();
            CompareScalar(vInWin, floats, 0.0f, CMPMODE::EQ, p1Tile);
            PipeBarrier<PIPE_V>();
            And(vInWin.ReinterpretCast<uint16_t>(), vInWin.ReinterpretCast<uint16_t>(),
                vHostMask.ReinterpretCast<uint16_t>(), p1MaskHalf);
            PipeBarrier<PIPE_V>();

            if (ti >= 2) {
                WaitFlag<HardEvent::MTE3_V>(outEvCur);
            }
            TranslateBlock128TileVec(
                curHost, curDev, srcPages, resPages, w1, w2, lower5, floats,
                vInWin, vValidH, vTmpM, hostRowsLim, maxSrcPage, nullBlock, p1Tile);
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
            const int64_t rowOff = int64_t(row) * locTopk + base;
            DataCopyPad(hostG[rowOff], curHost, DataCopyExtParams{1, p1TileB, 0, 0, 0});
            DataCopyPad(devG[int64_t(row) * devStride + base], curDev, DataCopyExtParams{1, p1TileB, 0, 0, 0});
            DataCopyPad(stageG[rowOff], curStage, DataCopyExtParams{1, p1TileB, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(outEvCur);
            row = nRow;
            colTile = nColTile;
        }
        if (myTiles >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (myTiles >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);

        // Single ReduceMax over maxColV (columns <= INT32_MAX/128 < 2^24 are exact in fp32).
        Cast(floats, maxColV, RoundMode::CAST_NONE, p1Tile);
        PipeBarrier<PIPE_V>();
        ReduceMax(floats, floats, redWork, p1Tile, false);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        const int32_t maxColSeen = int32_t(floats.GetValue(0));
        if (maxColSeen < winCap) {
            return coldCnt;
        }

        // Remaining windows [winCap .. maxColSeen]: merge per-window hits into hostG/devG,
        // and finalize stageG + coldCnt on the last window.
        coldCnt = 0;
        PipeBarrier<PIPE_ALL>();
        for (int32_t winOff = winCap; winOff <= maxColSeen; winOff += winCap) {
            const int32_t winLen = (p1Cols - winOff < winCap) ? (p1Cols - winOff) : winCap;
            const bool isLastWin = (winOff + winCap > maxColSeen);
            bool winPagesLoaded = false;
            Duplicate(winUpper, winLen - 1, p1Tile);
            PipeBarrier<PIPE_V>();

            for (int32_t ti = 0; ti < myTiles; ++ti) {
                const int32_t gTile = tStart + ti;
                const int32_t wRow = locFirst + gTile / tilesPerRow;
                const int32_t base = (gTile % tilesPerRow) * p1Tile;
                const int64_t rowOff = int64_t(wRow) * locTopk + base;
                const int64_t devOff = int64_t(wRow) * devStride + base;
                auto curTok = MakeUbTensor<int32_t>(tokAddr0, p1Tile);
                auto curHost = MakeUbTensor<int32_t>(hostAddr0, p1Tile);
                auto curDev = MakeUbTensor<int32_t>(devAddr0, p1Tile);
                auto curStage = MakeUbTensor<int32_t>(stageAddr0, p1Tile);

                Sync<HardEvent::V_MTE2>();
                DataCopyPad(curTok, logicalG[int64_t(wRow) * logicalStride + base],
                            DataCopyExtParams{1, p1TileB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();

                Max(w0, curTok, zeros5, p1Tile);
                Min(w1, curTok, upper5, p1Tile);
                PipeBarrier<PIPE_V>();
                Sub(w2, curTok, w0, p1Tile);
                Sub(w1, curTok, w1, p1Tile);
                PipeBarrier<PIPE_V>();
                Or(w2.ReinterpretCast<uint16_t>(), w2.ReinterpretCast<uint16_t>(),
                   w1.ReinterpretCast<uint16_t>(), p1Tile * 2);
                PipeBarrier<PIPE_V>();
                Cast(floats, w2, RoundMode::CAST_NONE, p1Tile);
                Min(w0, w0, upper5, p1Tile);
                PipeBarrier<PIPE_V>();
                CompareScalar(vHostMask, floats, 0.0f, CMPMODE::EQ, p1Tile);
                ShiftRight(colVec.ReinterpretCast<uint32_t>(), w0.ReinterpretCast<uint32_t>(), uint32_t(7), p1Tile);
                PipeBarrier<PIPE_V>();
                ShiftLeft(w2.ReinterpretCast<uint32_t>(), colVec.ReinterpretCast<uint32_t>(), uint32_t(7), p1Tile);
                PipeBarrier<PIPE_V>();
                Sub(w2, w0, w2, p1Tile);

                // localCol = colVec - winOff; vInWin = vHostMask && (0 <= localCol <= winLen - 1).
                Adds(w0, colVec, -winOff, p1Tile);
                PipeBarrier<PIPE_V>();
                Max(w1, w0, zeros5, p1Tile);
                Min(w5, w0, winUpper, p1Tile);
                PipeBarrier<PIPE_V>();
                Sub(tmpHost, w0, w1, p1Tile);
                Sub(w5, w0, w5, p1Tile);
                PipeBarrier<PIPE_V>();
                Or(tmpHost.ReinterpretCast<uint16_t>(), tmpHost.ReinterpretCast<uint16_t>(),
                   w5.ReinterpretCast<uint16_t>(), p1Tile * 2);
                PipeBarrier<PIPE_V>();
                Cast(floats, tmpHost, RoundMode::CAST_NONE, p1Tile);
                Min(w1, w1, winUpper, p1Tile);
                PipeBarrier<PIPE_V>();
                CompareScalar(vInWin, floats, 0.0f, CMPMODE::EQ, p1Tile);
                ShiftLeft(w1.ReinterpretCast<uint32_t>(), w1.ReinterpretCast<uint32_t>(), uint32_t(2), p1Tile);
                PipeBarrier<PIPE_V>();
                And(vInWin.ReinterpretCast<uint16_t>(), vInWin.ReinterpretCast<uint16_t>(),
                    vHostMask.ReinterpretCast<uint16_t>(), p1MaskHalf);
                PipeBarrier<PIPE_V>();

                Sync<HardEvent::V_S>();
                auto *inWinPtr = MakeUbPtr<const uint32_t>(eAddr + 4U * uint32_t(p1MaskWords) * 4U);
                uint32_t maskOr = 0;
                for (int32_t mw = 0; mw < p1MaskWords; ++mw) maskOr |= inWinPtr[mw];
                Sync<HardEvent::S_V>();
                if (maskOr == 0 && !isLastWin) continue;

                Sync<HardEvent::V_MTE2>();
                if (maskOr != 0 && !winPagesLoaded) {
                    DataCopyPad(srcPages, srcPageG[int64_t(request) * d.sourceStride + winOff],
                                DataCopyExtParams{1, uint32_t(winLen * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    DataCopyPad(resPages, resPageG[int64_t(state) * d.residentStride + winOff],
                                DataCopyExtParams{1, uint32_t(winLen * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    winPagesLoaded = true;
                }
                DataCopyPad(curHost, hostG[rowOff], DataCopyExtParams{1, p1TileB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                DataCopyPad(curDev, devG[devOff], DataCopyExtParams{1, p1TileB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();

                if (maskOr != 0) {
                    TranslateBlock128TileVec(
                        tmpHost, tmpDev, srcPages, resPages, w1, w2, lower5, floats,
                        vInWin, vValidH, vTmpM, hostRowsLim, maxSrcPage, nullBlock, p1Tile);
                    Select(curHost.ReinterpretCast<float>(), vInWin, tmpHost.ReinterpretCast<float>(),
                           curHost.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, p1Tile);
                    Select(curDev.ReinterpretCast<float>(), vInWin, tmpDev.ReinterpretCast<float>(),
                           curDev.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, p1Tile);
                    PipeBarrier<PIPE_V>();
                }
                if (isLastWin) {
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
                }

                Sync<HardEvent::V_MTE3>();
                if (maskOr != 0) {
                    DataCopyPad(hostG[rowOff], curHost, DataCopyExtParams{1, p1TileB, 0, 0, 0});
                    DataCopyPad(devG[devOff], curDev, DataCopyExtParams{1, p1TileB, 0, 0, 0});
                }
                if (isLastWin) {
                    DataCopyPad(stageG[rowOff], curStage, DataCopyExtParams{1, p1TileB, 0, 0, 0});
                }
                Sync<HardEvent::MTE3_V>();
            }
            PipeBarrier<PIPE_ALL>();
        }
        Sync<HardEvent::V_S>();
        return coldCnt;
    }

    // Shared 512-wide double-buffered page-table translation over tile range [tStart..tEnd).
    // Writes resolved (hostG), attention (devG), and physical staging (stageG = cold ? host : -1).
    // Used by both ProcessCooperative (Step 1A) and ProcessSingleGroupVec (Phase 1A).
    __aicore__ __attribute__((noinline)) int32_t TranslateTiles512Vec(
        int32_t tStart, int32_t tEnd, int32_t p1Cols)
    {
        if (tStart >= tEnd) return 0;
        constexpr int32_t p1Tile = int32_t(kResolverArch22VecChunk);
        constexpr int32_t p1MaskHalf = p1Tile / 16;
        constexpr int32_t p1MaskWords = int32_t(kResolverArch22VecMaskWords);
        static_assert(16 * p1Tile <= int32_t(kResolverArch22CoopMinOrderWords),
                      "TranslateTiles512Vec order[] scratch exceeds kResolverArch22CoopMinOrderWords");
        static_assert(2688 + p1Tile <= int32_t(kResolverArch22CoopMinExtraWords),
                      "TranslateTiles512Vec multi-window extra[] scratch exceeds kResolverArch22CoopMinExtraWords");
        const uint32_t oAddr = orderAddr;
        const uint32_t eAddr = extraAddr;
        const int32_t locTopk = topk;
        const int32_t locFirst = first;
        const int32_t tilesPerRow = locTopk / p1Tile;
        const int32_t myTiles = tEnd - tStart;
        constexpr uint32_t p1TileB = uint32_t(p1Tile) * 4U;

        auto srcPages  = MakeUbTensor<int32_t>(valuesAddr, uint32_t(valuesBytes >> 2));
        auto resPages  = MakeUbTensor<int32_t>(kKeysAddr, uint32_t(hashSize));
        auto vHostMask = MakeUbTensor<uint8_t>(eAddr + 0U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vValidH   = MakeUbTensor<uint8_t>(eAddr + 1U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vValidD   = MakeUbTensor<uint8_t>(eAddr + 2U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vCold     = MakeUbTensor<uint8_t>(eAddr + 3U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);
        auto vTmpM     = MakeUbTensor<uint8_t>(eAddr + 6U * uint32_t(p1MaskWords) * 4U, p1MaskWords * 4U);

        const uint32_t tokAddr0   = oAddr + 0U * p1TileB;
        const uint32_t tokAddr1   = oAddr + 1U * p1TileB;
        const uint32_t hostAddr0  = oAddr + 2U * p1TileB;
        const uint32_t hostAddr1  = oAddr + 3U * p1TileB;
        const uint32_t devAddr0   = oAddr + 4U * p1TileB;
        const uint32_t devAddr1   = oAddr + 5U * p1TileB;
        const uint32_t stageAddr0 = oAddr + 6U * p1TileB;
        const uint32_t stageAddr1 = oAddr + 7U * p1TileB;
        auto lower5 = MakeUbTensor<int32_t>(oAddr + 8U * p1TileB, p1Tile);
        auto upper5 = MakeUbTensor<int32_t>(oAddr + 9U * p1TileB, p1Tile);
        auto zeros5 = MakeUbTensor<int32_t>(oAddr + 10U * p1TileB, p1Tile);
        auto w0     = MakeUbTensor<int32_t>(oAddr + 11U * p1TileB, p1Tile);
        auto w1     = MakeUbTensor<int32_t>(oAddr + 12U * p1TileB, p1Tile);
        auto w2     = MakeUbTensor<int32_t>(oAddr + 13U * p1TileB, p1Tile);
        auto w5     = MakeUbTensor<int32_t>(oAddr + 14U * p1TileB, p1Tile);
        auto floats = MakeUbTensor<float>(oAddr + 15U * p1TileB, p1Tile);

        Duplicate(lower5, int32_t(-1), p1Tile);
        Duplicate(upper5, p1Cols * 128 - 1, p1Tile);
        Duplicate(zeros5, int32_t(0), p1Tile);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();

        const int32_t valsCols = valuesBytes / int32_t(sizeof(int32_t));
        const int32_t winCap = (hashSize < valsCols ? hashSize : valsCols) & ~7;
        const bool singleWindow = (p1Cols <= winCap);

        const int32_t win0Len = singleWindow ? p1Cols : winCap;
        DataCopyPad(srcPages, MakeGmTensor<int32_t>(d.pSource)[int64_t(request) * d.sourceStride],
                    DataCopyExtParams{1, uint32_t(win0Len * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(resPages, MakeGmTensor<int32_t>(d.pResident)[int64_t(state) * d.residentStride],
                    DataCopyExtParams{1, uint32_t(win0Len * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();

        if (!singleWindow) {
            return TranslateTiles512MultiWindow(tStart, tEnd, p1Cols, winCap);
        }

        auto logicalG = MakeGmTensor<int32_t>(d.pLogical);
        auto stageG   = MakeGmTensor<int32_t>(d.pPhysical);
        auto devG     = MakeGmTensor<int32_t>(d.pAttention);
        auto hostG    = MakeGmTensor<int32_t>(d.pResolved);

        const int64_t logicalStride = d.logicalStride;
        const int64_t devStride = d.attentionStride;
        const int32_t hostRowsLim = int32_t(d.hostRows);
        const int32_t maxSrcPage = hostRowsLim > 0 ? int32_t((int64_t(hostRowsLim) + 127) / 128) : 0;
        const int32_t nullBlock = int32_t(d.residentNullBlock);

        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        int32_t coldCnt = 0;
        int32_t row = locFirst + tStart / tilesPerRow;
        int32_t colTile = tStart % tilesPerRow;
        DataCopyPad(MakeUbTensor<int32_t>(tokAddr0, p1Tile),
                    logicalG[int64_t(row) * logicalStride + colTile * p1Tile],
                    DataCopyExtParams{1, p1TileB, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t ti = 0; ti < myTiles; ++ti) {
            const int32_t cur = ti & 1;
            const event_t inEvCur = cur ? EVENT_ID1 : EVENT_ID0;
            const event_t inEvNxt = cur ? EVENT_ID0 : EVENT_ID1;
            const event_t outEvCur = cur ? EVENT_ID3 : EVENT_ID2;
            const int32_t base = colTile * p1Tile;
            int32_t nRow = row;
            int32_t nColTile = colTile + 1;
            if (nColTile == tilesPerRow) {
                nColTile = 0;
                ++nRow;
            }

            if (ti + 1 < myTiles) {
                if (ti >= 1) WaitFlag<HardEvent::V_MTE2>(inEvNxt);
                DataCopyPad(MakeUbTensor<int32_t>(cur ? tokAddr0 : tokAddr1, p1Tile),
                            logicalG[int64_t(nRow) * logicalStride + nColTile * p1Tile],
                            DataCopyExtParams{1, p1TileB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(inEvNxt);
            }
            WaitFlag<HardEvent::MTE2_V>(inEvCur);
            const LocalTensor<int32_t> curTok   = MakeUbTensor<int32_t>(cur ? tokAddr1 : tokAddr0, p1Tile);
            const LocalTensor<int32_t> curHost  = MakeUbTensor<int32_t>(cur ? hostAddr1 : hostAddr0, p1Tile);
            const LocalTensor<int32_t> curDev   = MakeUbTensor<int32_t>(cur ? devAddr1 : devAddr0, p1Tile);
            const LocalTensor<int32_t> curStage = MakeUbTensor<int32_t>(cur ? stageAddr1 : stageAddr0, p1Tile);

            Max(w0, curTok, zeros5, p1Tile);
            Min(w1, curTok, upper5, p1Tile);
            PipeBarrier<PIPE_V>();
            Sub(w2, curTok, w0, p1Tile);
            Sub(w1, curTok, w1, p1Tile);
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
            if (ti + 2 < myTiles) SetFlag<HardEvent::V_MTE2>(inEvCur);

            if (ti >= 2) {
                WaitFlag<HardEvent::MTE3_V>(outEvCur);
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
            const int64_t rowOff = int64_t(row) * locTopk + base;
            DataCopyPad(hostG[rowOff], curHost, DataCopyExtParams{1, p1TileB, 0, 0, 0});
            DataCopyPad(devG[int64_t(row) * devStride + base], curDev, DataCopyExtParams{1, p1TileB, 0, 0, 0});
            DataCopyPad(stageG[rowOff], curStage, DataCopyExtParams{1, p1TileB, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(outEvCur);
            row = nRow;
            colTile = nColTile;
        }
        if (myTiles >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (myTiles >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        Sync<HardEvent::V_S>();
        return coldCnt;
    }

    // Templated compile-time-chunk cold-token union (kChunk = 1024 or 512):
    // Making kChunk & kKeysAddr compile-time constants folds all 21 UB tensor offsets and all
    // vector repeat counts into immediate operands, eliminating >100 stack spill loads/stores.
    template <int32_t kChunk>
    __aicore__ __attribute__((noinline)) void BuildColdHashTableVecImpl()
    {
        constexpr uint32_t kAddr = kKeysAddr;
        const uint32_t vAddr = valuesAddr;
        const uint32_t oAddr = orderAddr;
        const uint32_t eAddr = extraAddr;
        const int32_t locTopk = topk;
        const int32_t hSize = hashSize;
        auto keys = MakeUbTensor<int32_t>(kAddr, uint32_t(hSize));
        constexpr uint32_t chunkB = uint32_t(kChunk) * 4U;
        constexpr int32_t maskHalf = kChunk / 16;
        constexpr int32_t maskWords = maskHalf / 2;
        constexpr uint32_t maskB = uint32_t(maskWords) * 4U;
        const int32_t totalElems = (end - first) * locTopk;
        const int32_t numChunks = totalElems / kChunk;
        const int32_t row0Chunks = locTopk / kChunk;
        const int64_t grpBase = int64_t(first) * locTopk;

        const uint32_t inAddr0  = oAddr + 0U * chunkB;
        const uint32_t inAddr1  = oAddr + 1U * chunkB;
        const uint32_t outAddr0 = oAddr + 2U * chunkB;
        const uint32_t outAddr1 = oAddr + 3U * chunkB;
        auto tSafe = MakeUbTensor<int32_t>(oAddr + 4U * chunkB, kChunk);
        auto tA    = MakeUbTensor<int32_t>(oAddr + 5U * chunkB, kChunk);
        auto tB    = MakeUbTensor<int32_t>(oAddr + 6U * chunkB, kChunk);
        auto tH0   = MakeUbTensor<int32_t>(oAddr + 7U * chunkB, kChunk);
        auto tK0   = MakeUbTensor<int32_t>(oAddr + 8U * chunkB, kChunk);

        auto tH1      = MakeUbTensor<int32_t>(eAddr + 0U * chunkB, kChunk);
        auto tTmp1    = MakeUbTensor<int32_t>(eAddr + 1U * chunkB, kChunk);
        auto tTmp2    = MakeUbTensor<int32_t>(eAddr + 2U * chunkB, kChunk);
        auto floats   = MakeUbTensor<float>(eAddr + 3U * chunkB, kChunk);
        auto fSafe    = MakeUbTensor<float>(eAddr + 4U * chunkB, kChunk);
        auto idxChunk = MakeUbTensor<int32_t>(eAddr + 5U * chunkB, kChunk);
        auto zeros    = MakeUbTensor<int32_t>(eAddr + 6U * chunkB, kChunk);
        auto lower    = MakeUbTensor<int32_t>(eAddr + 7U * chunkB, kChunk);
        const uint32_t mOffB = eAddr + 8U * chunkB;
        auto vCold  = MakeUbTensor<uint8_t>(mOffB + 0U * maskB, maskB);
        auto vHit0  = MakeUbTensor<uint8_t>(mOffB + 1U * maskB, maskB);
        auto vMiss0 = MakeUbTensor<uint8_t>(mOffB + 2U * maskB, maskB);
        auto vTmpM  = MakeUbTensor<uint8_t>(mOffB + 3U * maskB, maskB);

        CreateVecIndex(idxChunk, int32_t(0), uint32_t(kChunk));
        Duplicate(zeros, int32_t(0), kChunk);
        Duplicate(lower, int32_t(-1), kChunk);
        Duplicate(keys, int32_t(-1), hSize);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();

        auto stageG = MakeGmTensor<int32_t>(d.pPhysical);
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;

        auto *orderedPtr = MakeUbPtr<int16_t>(vAddr);

        DataCopyPad(MakeUbTensor<int32_t>(inAddr0, kChunk), stageG[grpBase],
                    DataCopyExtParams{1, chunkB, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        bool skipProbeDense = false;
        for (int32_t c = 0; c < numChunks; ++c) {
            const int32_t cur = c & 1;
            const event_t inEvCur = cur ? EVENT_ID1 : EVENT_ID0;
            const event_t inEvNxt = cur ? EVENT_ID0 : EVENT_ID1;
            const event_t outEvCur = cur ? EVENT_ID3 : EVENT_ID2;
            const int64_t cOff = grpBase + int64_t(c) * kChunk;
            if (c + 1 < numChunks) {
                if (c >= 1) WaitFlag<HardEvent::V_MTE2>(inEvNxt);
                DataCopyPad(MakeUbTensor<int32_t>(cur ? inAddr0 : inAddr1, kChunk), stageG[cOff + kChunk],
                            DataCopyExtParams{1, chunkB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(inEvNxt);
            }
            WaitFlag<HardEvent::MTE2_V>(inEvCur);
            const uint32_t curOutAddr = cur ? outAddr1 : outAddr0;
            const LocalTensor<int32_t> curIn  = MakeUbTensor<int32_t>(cur ? inAddr1 : inAddr0, kChunk);
            const LocalTensor<int32_t> curOut = MakeUbTensor<int32_t>(curOutAddr, kChunk);
            Cast(floats, curIn, RoundMode::CAST_NONE, kChunk);
            Max(tSafe, curIn, zeros, kChunk);
            PipeBarrier<PIPE_V>();
            if (c + 2 < numChunks) SetFlag<HardEvent::V_MTE2>(inEvCur);
            CompareScalar(vCold, floats, 0.0f, CMPMODE::GE, kChunk);
            if (c >= 2) {
                WaitFlag<HardEvent::MTE3_V>(outEvCur);
            }
            if (c < row0Chunks || skipProbeDense) {
                ComputeHashVec(curOut, tSafe, tA, tB, kChunk);
                uint64_t coldCnt = 0;
                GatherMask(tTmp2, tSafe, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(kChunk), params, coldCnt);
                PipeBarrier<PIPE_V>();
                if (coldCnt == uint64_t(kChunk)) {
                    Sync<HardEvent::V_S>();
                    auto *khPtr = MakeUbPtr<const int32_t>(oAddr + 4U * chunkB);
                    auto *outPtr = MakeUbPtr<int32_t>(curOutAddr);
                    const int32_t prevU = uniqueCold;
                    BatchInsertOrderedDenseInPlace(khPtr, outPtr, orderedPtr, kChunk);
                    if (c >= row0Chunks && (uniqueCold - prevU) < (kChunk * 3 / 4)) {
                        skipProbeDense = false;
                    }
                    Sync<HardEvent::S_V>();
                } else if (coldCnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tA, idxChunk, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(kChunk), params, posCnt);
                    GatherMask(tB, curOut, vCold.ReinterpretCast<uint32_t>(), true, uint32_t(kChunk), params, posCnt);
                    PipeBarrier<PIPE_V>();
                    Duplicate(curOut, int32_t(-1), kChunk);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto *khPtr = MakeUbPtr<const int32_t>(eAddr + 2U * chunkB);
                    auto *kpPtr = MakeUbPtr<const int32_t>(oAddr + 5U * chunkB);
                    auto *khsPtr = MakeUbPtr<const int32_t>(oAddr + 6U * chunkB);
                    auto *outPtr = MakeUbPtr<int32_t>(curOutAddr);
                    const int32_t prevU = uniqueCold;
                    BatchInsertOrderedSparse(khPtr, kpPtr, khsPtr, outPtr, orderedPtr, int32_t(coldCnt));
                    if (c >= row0Chunks && (uniqueCold - prevU) < (int32_t(coldCnt) * 3 / 4)) {
                        skipProbeDense = false;
                    }
                    Sync<HardEvent::S_V>();
                } else {
                    Duplicate(curOut, int32_t(-1), kChunk);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                const uint64_t miss0Cnt = VecHash2ProbeCold(
                    tSafe, tA, tB, tH0, tK0, tH1, tTmp1, tTmp2, floats, fSafe,
                    zeros, vCold, vHit0, vMiss0, vTmpM, params, kChunk);
                Select(curOut.ReinterpretCast<float>(), vHit0, tH0.ReinterpretCast<float>(),
                       lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, kChunk);
                PipeBarrier<PIPE_V>();
                if (miss0Cnt >= uint64_t(kChunk * 3 / 4)) {
                    skipProbeDense = true;
                }
                if (miss0Cnt > 0) {
                    uint64_t posCnt = 0;
                    GatherMask(tA, idxChunk, vMiss0.ReinterpretCast<uint32_t>(), true, uint32_t(kChunk), params, posCnt);
                    GatherMask(tB, tH0, vMiss0.ReinterpretCast<uint32_t>(), true, uint32_t(kChunk), params, posCnt);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto *khPtr = MakeUbPtr<const int32_t>(eAddr + 2U * chunkB);
                    auto *kpPtr = MakeUbPtr<const int32_t>(oAddr + 5U * chunkB);
                    auto *khsPtr = MakeUbPtr<const int32_t>(oAddr + 6U * chunkB);
                    auto *outPtr = MakeUbPtr<int32_t>(curOutAddr);
                    BatchInsertOrderedSparse(khPtr, kpPtr, khsPtr, outPtr, orderedPtr, int32_t(miss0Cnt));
                    Sync<HardEvent::S_V>();
                }
            }
            Sync<HardEvent::V_MTE3>();
            DataCopyPad(stageG[cOff], curOut, DataCopyExtParams{1, chunkB, 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(outEvCur);
        }
        if (numChunks >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (numChunks >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        Sync<HardEvent::V_S>();
    }

    __aicore__ inline void BuildColdHashTableVec()
    {
        static_assert(9 * int32_t(kResolverArch22HashBuildWideChunk) <= int32_t(kResolverArch22CoopMinOrderWords),
                      "BuildColdHashTableVec 1024-wide order[] scratch exceeds kResolverArch22CoopMinOrderWords");
        static_assert(8 * int32_t(kResolverArch22VecChunk) + 4 * int32_t(kResolverArch22VecMaskWords) <=
                          int32_t(kResolverArch22CoopMinExtraWords),
                      "BuildColdHashTableVec 512-wide extra[] scratch exceeds kResolverArch22CoopMinExtraWords");
        const bool use1024 = (topk % int32_t(kResolverArch22HashBuildWideChunk) == 0) &&
                             (orderWords >= int32_t(kResolverArch22CoopMinOrderWords)) &&
                             (extraWords >= 8 * int32_t(kResolverArch22HashBuildWideChunk) + 256);
        if (use1024) {
            BuildColdHashTableVecImpl<int32_t(kResolverArch22HashBuildWideChunk)>();
        } else {
            BuildColdHashTableVecImpl<int32_t(kResolverArch22VecChunk)>();
        }
    }

    // Shared PIPE_V helper: map int16 hot-cache slots -> physical block-128 device token indices.
    __aicore__ inline void MapSlotsToDevBlock128Vec(
        const LocalTensor<int32_t> &dstDev,
        const LocalTensor<int16_t> &srcSlots16,
        const LocalTensor<int32_t> &blkTile,
        const LocalTensor<int32_t> &tmpA,
        const LocalTensor<int32_t> &tmpB,
        const LocalTensor<float> &tmpF,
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

    // Shared 512-wide PIPE_V miss-slot filter over ordered hash indices ordTile16[0..512):
    // Gathers values[ordTile16[i]], sets vNegMask where values[h] < 0 (miss), populates h32 with
    // int32 hash indices, and compacts miss hash indices into hFiltered, returning miss count.
    __aicore__ inline uint64_t FilterMissSlots512Vec(
        const LocalTensor<uint16_t> &hFiltered,
        const LocalTensor<int32_t> &h32,
        const LocalTensor<uint8_t> &vNegMask,
        const LocalTensor<int16_t> &ordTile16,
        const LocalTensor<int32_t> &hOff,
        const LocalTensor<int16_t> &vGathered,
        const LocalTensor<float> &vF,
        const GatherMaskParams &gm16)
    {
        auto values = ValuesT();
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
        auto *sU16 = reinterpret_cast<const __ubuf__ uint16_t *>(slotsPtr);
        const uint64_t n64 = uint64_t(uint32_t(n));
        uint64_t i = 0;
        for (; i + 3ULL < n64; i += 4ULL) {
            tagsUbPtr[uint64_t(sU16[i])]     = hostsPtr[i];
            tagsUbPtr[uint64_t(sU16[i + 1])] = hostsPtr[i + 1];
            tagsUbPtr[uint64_t(sU16[i + 2])] = hostsPtr[i + 2];
            tagsUbPtr[uint64_t(sU16[i + 3])] = hostsPtr[i + 3];
        }
        for (; i < n64; ++i) {
            tagsUbPtr[uint64_t(sU16[i])] = hostsPtr[i];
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

    struct CoopWsAddrs {
        uint64_t keys;
        uint64_t values;
        uint64_t ordered;
        uint64_t bitmap;
        uint64_t p2Hits;
        uint64_t p3Evict;
        uint64_t p3Hits;
        uint64_t meta;
    };

    // Cooperative Step 2: Parallel 512-wide double-buffered hot-tag scan over contiguous chunks
    // [myChunkOffset .. myChunkOffset + numMyChunks). Preserves ascending slot order across workers
    // and writes packed (slot << 16 | h) hits to ws.p2Hits plus 64B bitmaps to ws.bitmap.
    // Note: leader (sub == 0) keeps keys[] hot in UB from Step 1B; worker order[0..512) holds
    // prefetched tag chunk 0 when workerPrefetchedTag0 is true.
    __aicore__ __attribute__((noinline)) void CoopScanTagsVec(
        const CoopWsAddrs &ws,
        int64_t tagRowBase,
        int32_t sub,
        int32_t s2K,
        int32_t myChunkOffset,
        int32_t numMyChunks,
        bool workerPrefetchedTag0)
    {
        constexpr uint32_t kAddr = kKeysAddr;
        const uint32_t oAddr = orderAddr;
        const uint32_t eAddr = extraAddr;
        const uint32_t iAddr = ioAddr;
        const int32_t hSize = hashSize;
        if (numMyChunks > 0 && sub > 0) {
            auto wsKeysG = MakeGmTensor<int32_t>(ws.keys);
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(MakeUbTensor<int32_t>(kAddr, uint32_t(hSize)), wsKeysG[0],
                        DataCopyExtParams{1, uint32_t(hSize * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }

        int32_t totalSubHits = 0;
        if (numMyChunks > 0) {
            auto globalTags = MakeGmTensor<int32_t>(d.pTags);
            auto wsP2HitsG = MakeGmTensor<int32_t>(ws.p2Hits);
            auto wsBitmapG = MakeGmTensor<uint8_t>(ws.bitmap);
            constexpr int32_t p2Chunk = int32_t(kResolverArch22VecChunk);
            constexpr uint32_t p2ChunkB = uint32_t(p2Chunk) * 4U;
            constexpr int32_t p2MaskWords = int32_t(kResolverArch22VecMaskWords);
            constexpr uint32_t p2MaskB = uint32_t(p2MaskWords) * 4U;
            static_assert(12 * p2Chunk + 6 * p2MaskWords <= int32_t(kResolverArch22CoopMinOrderWords),
                          "CoopScanTagsVec order[] scratch exceeds kResolverArch22CoopMinOrderWords");
            static_assert(3 * p2Chunk <= int32_t(kResolverArch22CoopMinExtraWords),
                          "CoopScanTagsVec extra[] scratch exceeds kResolverArch22CoopMinExtraWords");
            const uint32_t tagAddr0 = oAddr;
            const uint32_t tagAddr1 = oAddr + p2ChunkB;
            auto tSafe   = MakeUbTensor<int32_t>(oAddr + 2U * p2ChunkB, p2Chunk);
            auto tA      = MakeUbTensor<int32_t>(oAddr + 3U * p2ChunkB, p2Chunk);
            auto tB      = MakeUbTensor<int32_t>(oAddr + 4U * p2ChunkB, p2Chunk);
            auto tH0     = MakeUbTensor<int32_t>(oAddr + 5U * p2ChunkB, p2Chunk);
            auto tK0     = MakeUbTensor<int32_t>(oAddr + 6U * p2ChunkB, p2Chunk);
            auto tH1     = MakeUbTensor<int32_t>(oAddr + 7U * p2ChunkB, p2Chunk);
            auto tTmp1   = MakeUbTensor<int32_t>(oAddr + 8U * p2ChunkB, p2Chunk);
            auto tTmp2   = MakeUbTensor<int32_t>(oAddr + 9U * p2ChunkB, p2Chunk);
            auto floats  = MakeUbTensor<float>(oAddr + 10U * p2ChunkB, p2Chunk);
            auto idxTile = MakeUbTensor<int32_t>(oAddr + 11U * p2ChunkB, p2Chunk);
            const uint32_t mOffB = oAddr + 12U * p2ChunkB;
            auto vPosMask = MakeUbTensor<uint8_t>(mOffB + 0U * p2MaskB, p2MaskB);
            auto vExact0  = MakeUbTensor<uint8_t>(mOffB + 1U * p2MaskB, p2MaskB);
            auto vColl0   = MakeUbTensor<uint8_t>(mOffB + 2U * p2MaskB, p2MaskB);
            auto vExact1  = MakeUbTensor<uint8_t>(mOffB + 3U * p2MaskB, p2MaskB);
            auto vColl1   = MakeUbTensor<uint8_t>(mOffB + 4U * p2MaskB, p2MaskB);
            auto vTmpMask = MakeUbTensor<uint8_t>(mOffB + 5U * p2MaskB, p2MaskB);
            auto fSafe      = MakeUbTensor<float>(eAddr, p2Chunk);
            auto tZeros     = MakeUbTensor<int32_t>(eAddr + p2ChunkB, p2Chunk);
            auto collOutBuf = MakeUbTensor<int32_t>(eAddr + 2U * p2ChunkB, p2Chunk);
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

            auto *keysPtr = MakeUbPtr<const int32_t>(kAddr);

            if (!workerPrefetchedTag0) {
                DataCopyPad(MakeUbTensor<int32_t>(tagAddr0, p2Chunk), globalTags[tagRowBase + int64_t(myChunkOffset) * p2Chunk],
                            DataCopyExtParams{1, p2ChunkB, 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

            for (int32_t ci = 0; ci < numMyChunks; ++ci) {
                const int32_t cur = ci & 1;
                const event_t evCur = cur ? EVENT_ID5 : EVENT_ID4;
                const event_t evNxt = cur ? EVENT_ID4 : EVENT_ID5;
                // Contiguous chunks guarantee strictly ascending slot order across chunks and workers!
                const int32_t c = myChunkOffset + ci;
                const int32_t base = c * p2Chunk;

                if (ci + 1 < numMyChunks) {
                    if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
                    const int32_t cNxt = c + 1;
                    DataCopyPad(MakeUbTensor<int32_t>(cur ? tagAddr0 : tagAddr1, p2Chunk),
                                globalTags[tagRowBase + int64_t(cNxt) * p2Chunk],
                                DataCopyExtParams{1, p2ChunkB, 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }
                WaitFlag<HardEvent::MTE2_V>(evCur);
                const LocalTensor<int32_t> curTags = MakeUbTensor<int32_t>(cur ? tagAddr1 : tagAddr0, p2Chunk);

                Cast(floats, curTags, RoundMode::CAST_NONE, p2Chunk);
                Max(tSafe, curTags, tZeros, p2Chunk);
                PipeBarrier<PIPE_V>();
                if (ci + 2 < numMyChunks) SetFlag<HardEvent::V_MTE2>(evCur);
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
                PipeBarrier<PIPE_V>();
                if (hitCnt > 0) {
                    Sync<HardEvent::V_MTE3>();
                    DataCopyPad(wsP2HitsG[wsP2Base + totalSubHits], tB,
                                DataCopyExtParams{1, uint32_t(hitCnt * sizeof(int32_t)), 0, 0, 0});
                    totalSubHits += int32_t(hitCnt);
                }

                if (coll1Cnt > 0) {
                    uint64_t pCnt = 0;
                    GatherMask(tTmp2, idxTile, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, pCnt);
                    GatherMask(tK0, tH1, vColl1.ReinterpretCast<uint32_t>(), true, uint32_t(p2Chunk), gParams, pCnt);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto *chPtr = MakeUbPtr<const int32_t>(oAddr + 8U * p2ChunkB);
                    auto *cpPtr = MakeUbPtr<const int32_t>(oAddr + 9U * p2ChunkB);
                    auto *csPtr = MakeUbPtr<const int32_t>(oAddr + 6U * p2ChunkB);
                    auto *bmPtr = MakeUbPtr<uint32_t>(mOffB + 1U * p2MaskB);
                    auto *coPtr = MakeUbPtr<int32_t>(eAddr + 2U * p2ChunkB);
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
                        DataCopyPad(wsP2HitsG[wsP2Base + totalSubHits], collOutBuf,
                                    DataCopyExtParams{1, uint32_t(resolvedC * sizeof(int32_t)), 0, 0, 0});
                        totalSubHits += resolvedC;
                    }
                } else {
                    Sync<HardEvent::V_MTE3>();
                }
                DataCopyPad(wsBitmapG[c * 64], vExact0, DataCopyExtParams{1, uint32_t(64), 0, 0, 0});
                Sync<HardEvent::MTE3_V>();
            }
        }
        if (sub < s2K) {
            auto wsMetaG = MakeGmTensor<int32_t>(ws.meta);
            MakeUbPtr<int32_t>(iAddr)[0] = totalSubHits;
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(wsMetaG[kResolverArch22MetaZone1Off + sub * kResolverArch22MetaSlotWords + 1],
                        MakeUbTensor<int32_t>(iAddr, 8),
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        }
    }

    // Cooperative Step 3 (leader sub == 0): Reverse-order 4x branchless hit merge into values[]
    // + 512-wide PIPE_V miss extraction into ws.ordered[0..misses) + ws.values export.
    // Leaves values[] hot in leader UB for Step 4 CoopEmitRows.
    __aicore__ __attribute__((noinline)) void CoopMergeAndExtractMisses(
        const CoopWsAddrs &ws,
        int32_t s2K,
        int32_t s2Q,
        int32_t s2Rem)
    {
        const uint32_t vAddr = valuesAddr;
        const uint32_t oAddr = orderAddr;
        const uint32_t iAddr = ioAddr;
        const int32_t hSize = hashSize;
        const int32_t locUnique = uniqueCold;
        auto wsMetaG = MakeGmTensor<int32_t>(ws.meta);
        auto wsP2HitsG = MakeGmTensor<int32_t>(ws.p2Hits);
        auto wsOrderedG = MakeGmTensor<int16_t>(ws.ordered);
        auto wsValuesG = MakeGmTensor<int16_t>(ws.values);
        auto values = MakeUbTensor<int16_t>(vAddr, uint32_t(hSize));
        Duplicate(values, int16_t(-1), hSize);
        PipeBarrier<PIPE_V>();
        DataCopyPad(MakeUbTensor<int32_t>(oAddr, uint32_t(s2K * kResolverArch22MetaSlotWords)),
                    wsMetaG[kResolverArch22MetaZone1Off],
                    DataCopyExtParams{1, uint32_t(s2K * kResolverArch22MetaSlotWords * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();
        auto *ordI32Ptr = MakeUbPtr<const int32_t>(oAddr);
        auto *ioPtr = MakeUbPtr<int32_t>(iAddr);
        int32_t activeCnt = 0;
        for (int32_t s = 0; s < s2K; ++s) {
            const int32_t cVal = ordI32Ptr[s * int32_t(kResolverArch22MetaSlotWords) + 1];
            if (cVal > 0) {
                ioPtr[activeCnt * 2 + 0] = s;
                ioPtr[activeCnt * 2 + 1] = cVal;
                ++activeCnt;
            }
        }
        auto *valuesPtr = MakeUbPtr<int16_t>(vAddr);
        int32_t uniqueHits = 0, totalHits = 0;
        constexpr int32_t kMergeChunk = int32_t(kResolverArch22Step2MergeChunk);
        constexpr int32_t kTaskListOff = int32_t(kResolverArch22MaxStep2Cores) * 2;
        static_assert(kTaskListOff + int32_t(kResolverArch22MaxStep2MergeTasks) * 2 <= 2 * kTile,
                      "Step 2 merge task list exceeds ioBuffer");
        static_assert(2 * kMergeChunk <= int32_t(kResolverArch22CoopMinOrderWords),
                      "Step 2 merge ping-pong buffers exceed kResolverArch22CoopMinOrderWords");
        const uint32_t mergeAddr0 = oAddr;
        const uint32_t mergeAddr1 = oAddr + uint32_t(kMergeChunk) * 4U;
        int32_t taskCnt = 0;
        for (int32_t ai = 0; ai < activeCnt; ++ai) {
            const int32_t s = ioPtr[ai * 2 + 0];
            const int32_t cnt = ioPtr[ai * 2 + 1];
            const int32_t sOff = s < s2Rem ? s * (s2Q + 1) : s2Rem * (s2Q + 1) + (s - s2Rem) * s2Q;
            const int32_t wsP2Base32 = sOff * int32_t(kResolverArch22VecChunk);
            for (int32_t off = 0; off < cnt; off += kMergeChunk) {
                const int32_t n = cnt - off < kMergeChunk ? cnt - off : kMergeChunk;
                ioPtr[kTaskListOff + taskCnt * 2 + 0] = wsP2Base32 + off;
                ioPtr[kTaskListOff + taskCnt * 2 + 1] = n;
                totalHits += n;
                ++taskCnt;
            }
        }
        if (taskCnt > 0) {
            // Process tasks & elements in REVERSE slot order -> blind 4x store with ZERO loads/branches!
            // Exact min-slot semantics even if duplicate tags exist in globalTags.
            Sync<HardEvent::S_MTE2>();
            const int32_t lastIdx = taskCnt - 1;
            DataCopyPad(MakeUbTensor<int32_t>(mergeAddr0, kMergeChunk), wsP2HitsG[ioPtr[kTaskListOff + lastIdx * 2]],
                        DataCopyExtParams{1, uint32_t(ioPtr[kTaskListOff + lastIdx * 2 + 1] * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            for (int32_t step = 0; step < taskCnt; ++step) {
                const int32_t ti = taskCnt - 1 - step;
                const int32_t cur = step & 1;
                const event_t evCur = cur ? EVENT_ID1 : EVENT_ID0;
                const event_t evNxt = cur ? EVENT_ID0 : EVENT_ID1;
                if (step + 1 < taskCnt) {
                    if (step >= 1) WaitFlag<HardEvent::S_MTE2>(evNxt);
                    const int32_t tiNxt = ti - 1;
                    DataCopyPad(MakeUbTensor<int32_t>(cur ? mergeAddr0 : mergeAddr1, kMergeChunk),
                                wsP2HitsG[ioPtr[kTaskListOff + tiNxt * 2]],
                                DataCopyExtParams{1, uint32_t(ioPtr[kTaskListOff + tiNxt * 2 + 1] * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(evNxt);
                }
                WaitFlag<HardEvent::MTE2_S>(evCur);
                const int64_t n = int64_t(ioPtr[kTaskListOff + ti * 2 + 1]);
                auto *mp = MakeUbPtr<const uint32_t>(cur ? mergeAddr1 : mergeAddr0);
                int64_t i = n - 1;
                for (; i >= 3; i -= 4) {
                    const uint64_t p0 = uint64_t(mp[i]), p1 = uint64_t(mp[i - 1]),
                                   p2 = uint64_t(mp[i - 2]), p3 = uint64_t(mp[i - 3]);
                    valuesPtr[p0 & 0xFFFFULL] = int16_t(p0 >> 16);
                    valuesPtr[p1 & 0xFFFFULL] = int16_t(p1 >> 16);
                    valuesPtr[p2 & 0xFFFFULL] = int16_t(p2 >> 16);
                    valuesPtr[p3 & 0xFFFFULL] = int16_t(p3 >> 16);
                }
                for (; i >= 0; --i) {
                    const uint64_t p = uint64_t(mp[i]);
                    valuesPtr[p & 0xFFFFULL] = int16_t(p >> 16);
                }
                if (step + 2 < taskCnt) SetFlag<HardEvent::S_MTE2>(evCur);
            }
        }

        // Single PIPE_V pass over ordBuf[0..locUnique) extracts misses AND computes exact uniqueHits!
        auto ordBuf = MakeUbTensor<int16_t>(oAddr, uint32_t(orderWords) * 2U);
        Sync<HardEvent::S_MTE2>();
        DataCopyPad(ordBuf, wsOrderedG[0],
                    DataCopyExtParams{1, uint32_t(locUnique * sizeof(int16_t)), 0, 0, 0},
                    DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        auto *ordPtr = MakeUbPtr<int16_t>(oAddr);
        int32_t mFound = 0;
        const uint32_t mScratchBaseB = oAddr + uint32_t(orderWords - int32_t(kResolverArch22MergeScratchWords)) * 4U;
        if (totalHits == 0) {
            // 100% miss fast path: ws.orderedG already holds exact missHashIdx = ordBuf!
            auto *ordU16 = reinterpret_cast<const __ubuf__ uint16_t *>(ordPtr);
            const uint64_t u64 = uint64_t(uint32_t(locUnique));
            uint64_t i = 0;
            for (; i + 3ULL < u64; i += 4ULL) {
                valuesPtr[uint64_t(ordU16[i])]     = int16_t(-(int32_t(i) + 2));
                valuesPtr[uint64_t(ordU16[i + 1])] = int16_t(-(int32_t(i) + 3));
                valuesPtr[uint64_t(ordU16[i + 2])] = int16_t(-(int32_t(i) + 4));
                valuesPtr[uint64_t(ordU16[i + 3])] = int16_t(-(int32_t(i) + 5));
            }
            for (; i < u64; ++i) {
                valuesPtr[uint64_t(ordU16[i])] = int16_t(-(int32_t(i) + 2));
            }
            mFound = locUnique;
        } else {
            constexpr int32_t chunk = int32_t(kResolverArch22VecChunk);
            constexpr uint32_t chunkB = uint32_t(chunk) * 4U;
            static_assert(5 * chunk + int32_t(kResolverArch22VecMaskWords) <=
                              int32_t(kResolverArch22MergeScratchWords),
                          "CoopMergeAndExtractMisses scratch exceeds kResolverArch22MergeScratchWords");
            auto h32       = MakeUbTensor<int32_t>(mScratchBaseB + 0U * chunkB, chunk);
            auto hOff      = MakeUbTensor<int32_t>(mScratchBaseB + 1U * chunkB, chunk);
            auto vGathered = MakeUbTensor<int16_t>(mScratchBaseB + 2U * chunkB, chunk);
            auto vF        = MakeUbTensor<float>(mScratchBaseB + 3U * chunkB, chunk);
            auto hFiltered = MakeUbTensor<uint16_t>(mScratchBaseB + 4U * chunkB, chunk);
            auto vNegMask  = MakeUbTensor<uint8_t>(mScratchBaseB + 5U * chunkB, uint32_t(kResolverArch22VecMaskWords) * 4U);
            GatherMaskParams gm16;
            gm16.repeatTimes = 1;
            gm16.src0BlockStride = 1;
            gm16.src0RepeatStride = 8;
            gm16.src1RepeatStride = 8;
            const int32_t vecU = (locUnique / chunk) * chunk;
            Sync<HardEvent::S_V>();
            for (int32_t off = 0; off < vecU; off += chunk) {
                const uint64_t cnt16 = FilterMissSlots512Vec(
                    hFiltered, h32, vNegMask, MakeUbTensor<int16_t>(oAddr + uint32_t(off) * 2U, chunk),
                    hOff, vGathered, vF, gm16);
                if (cnt16 > 0) {
                    Sync<HardEvent::V_S>();
                    auto *hfPtr = MakeUbPtr<const uint16_t>(mScratchBaseB + 4U * chunkB);
                    uint64_t mf = uint64_t(uint32_t(mFound));
                    uint64_t i = 0;
                    for (; i + 3ULL < cnt16; i += 4ULL) {
                        const uint64_t h0 = uint64_t(hfPtr[i]),     h1 = uint64_t(hfPtr[i + 1]),
                                       h2 = uint64_t(hfPtr[i + 2]), h3 = uint64_t(hfPtr[i + 3]);
                        valuesPtr[h0] = int16_t(-(int32_t(mf) + 2)); ordPtr[mf]     = int16_t(h0);
                        valuesPtr[h1] = int16_t(-(int32_t(mf) + 3)); ordPtr[mf + 1] = int16_t(h1);
                        valuesPtr[h2] = int16_t(-(int32_t(mf) + 4)); ordPtr[mf + 2] = int16_t(h2);
                        valuesPtr[h3] = int16_t(-(int32_t(mf) + 5)); ordPtr[mf + 3] = int16_t(h3);
                        mf += 4ULL;
                    }
                    for (; i < cnt16; ++i) {
                        const uint64_t h = uint64_t(hfPtr[i]);
                        valuesPtr[h] = int16_t(-(int32_t(mf) + 2));
                        ordPtr[mf++] = int16_t(h);
                    }
                    mFound = int32_t(mf);
                    Sync<HardEvent::S_V>();
                }
            }
            Sync<HardEvent::V_S>();
            int32_t mf = mFound;
            for (int32_t i = vecU; i < locUnique; ++i) {
                const int32_t h = int32_t(ordPtr[i]);
                if (valuesPtr[h] < 0) {
                    valuesPtr[h] = int16_t(-(mf + 2));
                    ordPtr[mf++] = int16_t(h);
                }
            }
            mFound = mf;
            if (mFound > 0) {
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(wsOrderedG[0], ordBuf,
                            DataCopyExtParams{1, uint32_t(mFound * sizeof(int16_t)), 0, 0, 0});
            }
        }
        misses = mFound;
        uniqueHits = locUnique - mFound;

        ioPtr[0] = uniqueHits;
        ioPtr[1] = totalHits;
        ioPtr[2] = mFound;
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(wsValuesG[0], values,
                    DataCopyExtParams{1, uint32_t(hSize * sizeof(int16_t)), 0, 0, 0});
        DataCopyPad(wsMetaG[3], MakeUbTensor<int32_t>(iAddr, 8), DataCopyExtParams{1, uint32_t(3 * sizeof(int32_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>();
    }

    // Cooperative Step 3 (worker w = sub - 1 in 0..p3W-1): Parallel 512-wide PIPE_V PartitionLru512Vec.
    // When fitsFullUb is true (lruInUb == true), evStage16 (keys[]) and htStage16 (values[]) remain
    // resident in worker UB across Barrier 4 so CoopWriteLruSlice writes directly from UB to globalLru.
    __aicore__ __attribute__((noinline)) void CoopPartitionLruWorker(
        const CoopWsAddrs &ws,
        int32_t w,
        int32_t p3W,
        int32_t totalLruChunks,
        bool &lruInUb,
        int32_t &lruSubHits,
        int32_t &lruSubEvict)
    {
        constexpr uint32_t kAddr = kKeysAddr;
        const uint32_t vAddr = valuesAddr;
        const uint32_t oAddr = orderAddr;
        const uint32_t eAddr = extraAddr;
        const uint32_t iAddr = ioAddr;
        const int32_t locHot = hot;
        const int32_t cStart = (w * totalLruChunks) / p3W;
        const int32_t cEnd = ((w + 1) * totalLruChunks) / p3W;
        const int32_t myLruChunks = cEnd - cStart;
        int32_t hSub = 0, mSub = 0, errSub = 0;
        constexpr int32_t p3Chunk = int32_t(kResolverArch22VecChunk);
        constexpr uint32_t p3ChunkB16 = uint32_t(p3Chunk) * 2U;
        static_assert(4112 + int32_t(kResolverArch22VecMaskWords) <= int32_t(kResolverArch22CoopMinOrderWords),
                      "CoopPartitionLruWorker order[] scratch exceeds kResolverArch22CoopMinOrderWords");
        static_assert(1024 + 8 <= int32_t(kResolverArch22CoopMinExtraWords),
                      "CoopPartitionLruWorker extra[] scratch exceeds kResolverArch22CoopMinExtraWords");
        const int32_t hitBitmapBytes = ((locHot + 255) / 256) * 32;
        auto hitBitmap16 = MakeUbTensor<uint16_t>(eAddr, uint32_t(hitBitmapBytes >> 1));
        auto bitLut16    = MakeUbTensor<uint16_t>(eAddr + 1024U * 4U, 16);
        const int32_t evCap = hashSize * 2;
        const int32_t htCap = valuesBytes / 2;
        const int32_t myMaxSlots = myLruChunks * p3Chunk;
        const bool fitsFullUb = (myMaxSlots <= evCap) && (myMaxSlots <= htCap);
        auto evStage16 = MakeUbTensor<int16_t>(kAddr, uint32_t(evCap));
        auto htStage16 = MakeUbTensor<int16_t>(vAddr, uint32_t(htCap));
        auto *evStagePtr = MakeUbPtr<int16_t>(kAddr);
        auto *htStagePtr = MakeUbPtr<int16_t>(vAddr);
        int32_t evBufCnt = 0, htBufCnt = 0;

        if (myLruChunks > 0) {
            auto wsBitmapG = MakeGmTensor<uint8_t>(ws.bitmap);
            auto wsP3EvictG = MakeGmTensor<int16_t>(ws.p3Evict);
            auto wsP3HitsG = MakeGmTensor<int16_t>(ws.p3Hits);
            const uint32_t lruAddr0 = oAddr;
            const uint32_t lruAddr1 = oAddr + 256U * 4U;
            auto slot32    = MakeUbTensor<int32_t>(oAddr + 512U * 4U, p3Chunk);
            auto tmp32     = MakeUbTensor<int32_t>(oAddr + 1024U * 4U, p3Chunk);
            auto byteOff   = MakeUbTensor<int32_t>(oAddr + 1536U * 4U, p3Chunk);
            auto slotF     = MakeUbTensor<float>(oAddr + 2048U * 4U, p3Chunk);
            auto w16       = MakeUbTensor<uint16_t>(oAddr + 2560U * 4U, p3Chunk);
            auto b16       = MakeUbTensor<uint16_t>(oAddr + 2816U * 4U, p3Chunk);
            auto hitOut16  = MakeUbTensor<uint16_t>(oAddr + 3072U * 4U, p3Chunk);
            auto missOut16 = MakeUbTensor<uint16_t>(oAddr + 3328U * 4U, p3Chunk);
            auto minV      = MakeUbTensor<int16_t>(oAddr + 3584U * 4U, p3Chunk);
            auto maxV      = MakeUbTensor<int16_t>(oAddr + 3840U * 4U, p3Chunk);
            auto hitMask   = MakeUbTensor<uint8_t>(oAddr + 4096U * 4U, 64);
            auto missMask  = MakeUbTensor<uint8_t>(oAddr + 4112U * 4U, 64);

            auto *lutPtr = MakeUbPtr<uint16_t>(eAddr + 1024U * 4U);
            for (int32_t bi = 0; bi < 16; ++bi) {
                lutPtr[bi] = uint16_t(1U << bi);
            }
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(MakeUbTensor<uint8_t>(eAddr, uint32_t(hitBitmapBytes)), wsBitmapG[0],
                        DataCopyExtParams{1, uint32_t(hitBitmapBytes), 0, 0, 0},
                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            Duplicate(minV, int16_t(locHot), p3Chunk);
            Duplicate(maxV, int16_t(-1), p3Chunk);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::MTE2_V>();

            GlobalTensor<int16_t> globalLru;
            globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pLru));
            const int64_t lruRowBase = int64_t(state) * locHot;
            const int64_t wsSliceBase = int64_t(cStart) * p3Chunk;

            GatherMaskParams gParams16;
            gParams16.repeatTimes = 1;
            gParams16.src0BlockStride = 1;
            gParams16.src0RepeatStride = 8;
            gParams16.src1RepeatStride = 8;

            DataCopyPad(MakeUbTensor<int16_t>(lruAddr0, p3Chunk), globalLru[lruRowBase + wsSliceBase],
                        DataCopyExtParams{1, p3ChunkB16, 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);

            auto *hitOutPtr = MakeUbPtr<const int16_t>(oAddr + 3072U * 4U);
            auto *missOutPtr = MakeUbPtr<const int16_t>(oAddr + 3328U * 4U);
            for (int32_t ci = 0; ci < myLruChunks; ++ci) {
                const int32_t cur = ci & 1;
                const event_t evCur = cur ? EVENT_ID5 : EVENT_ID4;
                const event_t evNxt = cur ? EVENT_ID4 : EVENT_ID5;
                const int32_t base = (cStart + ci) * p3Chunk;
                if (ci + 1 < myLruChunks) {
                    if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
                    DataCopyPad(MakeUbTensor<int16_t>(cur ? lruAddr0 : lruAddr1, p3Chunk),
                                globalLru[lruRowBase + base + p3Chunk],
                                DataCopyExtParams{1, p3ChunkB16, 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }
                WaitFlag<HardEvent::MTE2_V>(evCur);
                uint64_t hitCnt = 0, missCnt = 0;
                PartitionLru512Vec(
                    MakeUbTensor<int16_t>(cur ? lruAddr1 : lruAddr0, p3Chunk),
                    hitBitmap16, bitLut16, slot32, tmp32, byteOff, slotF,
                    w16, b16, hitOut16, missOut16, minV, maxV, hitMask, missMask,
                    gParams16, hitCnt, missCnt);
                if (ci + 2 < myLruChunks) SetFlag<HardEvent::V_MTE2>(evCur);

                const int32_t hc = int32_t(hitCnt);
                const int32_t mc = int32_t(missCnt);
                if (fitsFullUb) {
                    Sync<HardEvent::V_S>();
                    if (mc > 0) {
                        CopyInt16Fast(evStagePtr + mSub, missOutPtr, mc);
                        mSub += mc;
                    }
                    if (hc > 0) {
                        CopyInt16Fast(htStagePtr + hSub, hitOutPtr, hc);
                        hSub += hc;
                    }
                    Sync<HardEvent::S_V>();
                } else {
                    Sync<HardEvent::V_S>();
                    if (mc > 0) {
                        if (evBufCnt + mc > evCap) {
                            Sync<HardEvent::S_MTE3>();
                            DataCopyPad(wsP3EvictG[wsSliceBase + mSub - evBufCnt], evStage16,
                                        DataCopyExtParams{1, uint32_t(evBufCnt * sizeof(int16_t)), 0, 0, 0});
                            Sync<HardEvent::MTE3_S>();
                            evBufCnt = 0;
                        }
                        CopyInt16Fast(evStagePtr + evBufCnt, missOutPtr, mc);
                        evBufCnt += mc;
                        mSub += mc;
                    }
                    if (hc > 0) {
                        if (htBufCnt + hc > htCap) {
                            Sync<HardEvent::S_MTE3>();
                            DataCopyPad(wsP3HitsG[wsSliceBase + hSub - htBufCnt], htStage16,
                                        DataCopyExtParams{1, uint32_t(htBufCnt * sizeof(int16_t)), 0, 0, 0});
                            Sync<HardEvent::MTE3_S>();
                            htBufCnt = 0;
                        }
                        CopyInt16Fast(htStagePtr + htBufCnt, hitOutPtr, hc);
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
                // Write ONLY evStage16 to wsP3EvictG[wsSliceBase]; htStage16 stays hot in UB!
                if (mSub > 0) {
                    DataCopyPad(wsP3EvictG[wsSliceBase], evStage16,
                                DataCopyExtParams{1, uint32_t(mSub * sizeof(int16_t)), 0, 0, 0});
                }
                lruInUb = true;
            } else {
                if (evBufCnt > 0) {
                    DataCopyPad(wsP3EvictG[wsSliceBase + mSub - evBufCnt], evStage16,
                                DataCopyExtParams{1, uint32_t(evBufCnt * sizeof(int16_t)), 0, 0, 0});
                }
                if (htBufCnt > 0) {
                    DataCopyPad(wsP3HitsG[wsSliceBase + hSub - htBufCnt], htStage16,
                                DataCopyExtParams{1, uint32_t(htBufCnt * sizeof(int16_t)), 0, 0, 0});
                }
            }
            lruSubHits = hSub;
            lruSubEvict = mSub;
        } else {
            lruInUb = true;
        }
        auto wsMetaG = MakeGmTensor<int32_t>(ws.meta);
        auto *mPtr = MakeUbPtr<int32_t>(iAddr);
        mPtr[0] = hSub;
        mPtr[1] = mSub;
        mPtr[2] = errSub;
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(wsMetaG[kResolverArch22MetaZone2Off + w * kResolverArch22MetaSlotWords],
                    MakeUbTensor<int32_t>(iAddr, 8),
                    DataCopyExtParams{1, uint32_t(3 * sizeof(int32_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>();
    }

    // Cooperative Step 4 (worker w = sub - 1 in 0..p3W-1): Parallel direct write of each worker's
    // partitioned evict/remaining/hit slices into globalLru. Must run BEFORE CoopEmitRows or
    // CoopUpdateGlobalTags reuses keys[] / values[] when lruInUb is true.
    __aicore__ __attribute__((noinline)) void CoopWriteLruSlice(
        const CoopWsAddrs &ws,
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
        auto globalLru = MakeGmTensor<int16_t>(d.pLru);
        const int64_t lruRowBase = int64_t(state) * hot;
        if (lruInUb) {
            auto evStage16 = MakeUbTensor<int16_t>(kKeysAddr, uint32_t(hashSize) * 2U);
            auto htStage16 = MakeUbTensor<int16_t>(valuesAddr, uint32_t(valuesBytes >> 1));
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
                DataCopyPad(globalLru[lruRowBase + remaining + misses + hitPrefix], htStage16,
                            DataCopyExtParams{1, uint32_t(lruSubHits * sizeof(int16_t)), 0, 0, 0});
            }
            Sync<HardEvent::MTE3_S>();
        } else {
            auto wsP3EvictG = MakeGmTensor<int16_t>(ws.p3Evict);
            auto wsP3HitsG = MakeGmTensor<int16_t>(ws.p3Hits);
            const int64_t wsSliceBase = int64_t((w * totalLruChunks) / p3W) * 512;
            auto stg16 = MakeUbTensor<int16_t>(orderAddr, uint32_t(orderWords) * 2U);
            constexpr int32_t kLruChunk = 4096;
            int32_t mPart = 0;
            if (evPrefix < misses && lruSubEvict > 0) {
                mPart = (misses - evPrefix) < lruSubEvict ? (misses - evPrefix) : lruSubEvict;
                for (int32_t off = 0; off < mPart; off += kLruChunk) {
                    const int32_t n = mPart - off < kLruChunk ? mPart - off : kLruChunk;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(stg16, wsP3EvictG[wsSliceBase + off], DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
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
                    DataCopyPad(stg16, wsP3EvictG[wsSliceBase + mPart + off], DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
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
                DataCopyPad(stg16, wsP3HitsG[wsSliceBase + off], DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_MTE3>();
                DataCopyPad(globalLru[lruRowBase + remaining + misses + hitPrefix + off], stg16,
                            DataCopyExtParams{1, uint32_t(n * sizeof(int16_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
        }
    }

    // Cooperative Step 4 (doesSwapLists on sub == 0): Double-buffered 512-wide PIPE_V generation
    // of swapHostG and swapDevG from keys[], ws.ordered[0..misses), and evictSlots16.
    __aicore__ __attribute__((noinline)) void CoopEmitSwapListsVec(
        const CoopWsAddrs &ws,
        bool doesEmit,
        const int32_t *p3EvCnt,
        int32_t p3W,
        int32_t totalLruChunks)
    {
        constexpr uint32_t kAddr = kKeysAddr;
        const uint32_t vAddr = valuesAddr;
        const uint32_t oAddr = orderAddr;
        const uint32_t eAddr = extraAddr;
        const int32_t locMisses = misses;
        const int32_t hSize = hashSize;
        auto keys = MakeUbTensor<int32_t>(kAddr, uint32_t(hSize));
        if (doesEmit) {
            auto wsKeysG = MakeGmTensor<int32_t>(ws.keys);
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(keys, wsKeysG[0],
                        DataCopyExtParams{1, uint32_t(hSize * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }
        auto evictSlots16 = MakeUbTensor<int16_t>(oAddr, uint32_t(orderWords) * 2U);
        if (!doesEmit) {
            CoopLoadEvictSlices(evictSlots16, ws.p3Evict, p3EvCnt, p3W, totalLruChunks);
        }
        {
            auto *evPadPtr = MakeUbPtr<int16_t>(oAddr);
            const int32_t evPadEnd = (locMisses + 63) & ~63;
            for (int32_t z = locMisses; z < evPadEnd; ++z) evPadPtr[z] = 0;
        }
        constexpr int32_t swChunk = int32_t(kResolverArch22VecChunk);
        static_assert(8 * swChunk == int32_t(kResolverArch22SwapListValuesWords) &&
                          int32_t(kResolverArch22SwapListValuesWords) * 2 <= int32_t(kResolverArch22CoopMinHashSize),
                      "CoopEmitSwapListsVec values[] scratch exceeds kResolverArch22CoopMinHashSize");
        static_assert(swChunk <= int32_t(kResolverArch22CoopMinExtraWords),
                      "CoopEmitSwapListsVec extra[] scratch exceeds kResolverArch22CoopMinExtraWords");
        auto blkTile = MakeUbTensor<int32_t>(vAddr, swChunk);
        PreloadHotBlocks(blkTile);
        const uint32_t mhAddr0     = vAddr + 512U * 4U;
        const uint32_t mhAddr1     = vAddr + 768U * 4U;
        const uint32_t swHostAddr0 = vAddr + 1024U * 4U;
        const uint32_t swHostAddr1 = vAddr + 1536U * 4U;
        const uint32_t swDevAddr0  = vAddr + 2048U * 4U;
        const uint32_t swDevAddr1  = vAddr + 2560U * 4U;
        auto tmpA = MakeUbTensor<int32_t>(vAddr + 3072U * 4U, swChunk);
        auto tmpB = MakeUbTensor<int32_t>(vAddr + 3584U * 4U, swChunk);
        auto tmpF = MakeUbTensor<float>(eAddr, swChunk);
        Duplicate(MakeUbTensor<int16_t>(mhAddr0, 512), int16_t(0), 512);
        Duplicate(MakeUbTensor<int16_t>(mhAddr1, 512), int16_t(0), 512);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE2>();
        Sync<HardEvent::S_MTE2>();

        GlobalTensor<int32_t> swapHostG, swapDevG;
        swapHostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pSwapHost));
        swapDevG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pSwapDevice));
        const int64_t swapBase = int64_t(first) * topk;
        const int32_t numSw = (locMisses + 511) / 512;

        auto wsOrderedG = MakeGmTensor<int16_t>(ws.ordered);
        const int32_t n0 = locMisses < 512 ? locMisses : 512;
        DataCopyPad(MakeUbTensor<int16_t>(mhAddr0, 512), wsOrderedG[0],
                    DataCopyExtParams{1, uint32_t(n0 * sizeof(int16_t)), 0, 0, 0},
                    DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t ci = 0; ci < numSw; ++ci) {
            const int32_t cur = ci & 1;
            const event_t inEvCur = cur ? EVENT_ID1 : EVENT_ID0;
            const event_t inEvNxt = cur ? EVENT_ID0 : EVENT_ID1;
            const event_t outEvCur = cur ? EVENT_ID3 : EVENT_ID2;
            const int32_t r = ci * 512;
            const int32_t n = locMisses - r < 512 ? locMisses - r : 512;
            const int32_t nVec = (n + 63) & ~63;
            if (ci + 1 < numSw) {
                if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(inEvNxt);
                const int32_t nr = r + 512;
                const int32_t nn = locMisses - nr < 512 ? locMisses - nr : 512;
                DataCopyPad(MakeUbTensor<int16_t>(cur ? mhAddr0 : mhAddr1, 512), wsOrderedG[nr],
                            DataCopyExtParams{1, uint32_t(nn * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(inEvNxt);
            }
            WaitFlag<HardEvent::MTE2_V>(inEvCur);
            const uint32_t curMhAddr = cur ? mhAddr1 : mhAddr0;
            if (n < nVec) {
                Sync<HardEvent::V_S>();
                auto *mhPad = MakeUbPtr<int16_t>(curMhAddr);
                for (int32_t z = n; z < nVec; ++z) mhPad[z] = 0;
                Sync<HardEvent::S_V>();
            }
            if (ci >= 2) {
                WaitFlag<HardEvent::MTE3_V>(outEvCur);
            }
            Cast(tmpF, MakeUbTensor<int16_t>(curMhAddr, nVec), RoundMode::CAST_NONE, nVec);
            PipeBarrier<PIPE_V>();
            if (ci + 2 < numSw) SetFlag<HardEvent::V_MTE2>(inEvCur);
            Cast(tmpA, tmpF, RoundMode::CAST_RINT, nVec);
            PipeBarrier<PIPE_V>();
            ShiftLeft(tmpA.ReinterpretCast<uint32_t>(), tmpA.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
            PipeBarrier<PIPE_V>();
            const LocalTensor<int32_t> curSwHost = MakeUbTensor<int32_t>(cur ? swHostAddr1 : swHostAddr0, 512);
            const LocalTensor<int32_t> curSwDev  = MakeUbTensor<int32_t>(cur ? swDevAddr1 : swDevAddr0, 512);
            Gather(curSwHost, keys, tmpA.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));

            MapSlotsToDevBlock128Vec(curSwDev, MakeUbTensor<int16_t>(oAddr + uint32_t(r) * 2U, nVec),
                                     blkTile, tmpA, tmpB, tmpF, nVec);
            Sync<HardEvent::V_MTE3>();
            DataCopyPad(swapHostG[swapBase + r], curSwHost,
                        DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
            DataCopyPad(swapDevG[swapBase + r], curSwDev,
                        DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
            SetFlag<HardEvent::MTE3_V>(outEvCur);
        }
        if (numSw >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        if (numSw >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        Sync<HardEvent::V_S>();
    }

    // Cooperative Step 4 (doesUpdateTags on tagCore): Independent globalTags update directly from
    // ws.keys + ws.ordered + ws.p3Evict (runs in parallel with sub == 0 swapLists when tagCore == 1).
    __aicore__ __attribute__((noinline)) void CoopUpdateGlobalTags(
        const CoopWsAddrs &ws,
        int64_t tagRowBase,
        int32_t sub,
        bool doesEmit,
        bool doesSwapLists,
        const int32_t *p3EvCnt,
        int32_t p3W,
        int32_t totalLruChunks)
    {
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
        auto extra = ExtraT();
        auto globalTags = MakeGmTensor<int32_t>(d.pTags);
        auto wsOrderedG = MakeGmTensor<int16_t>(ws.ordered);
        if (sub != 0 || (doesEmit && !doesSwapLists)) {
            auto wsKeysG = MakeGmTensor<int32_t>(ws.keys);
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(keys, wsKeysG[0],
                        DataCopyExtParams{1, uint32_t(hashSize * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
        }
        const int32_t tagScatterThreshold = TagScatterThreshold(hot);
        const bool canBulkTags = (misses > tagScatterThreshold) &&
                                 (((misses + 63) & ~63) <= orderWords) && (misses <= extraWords * 2);
        if (!canBulkTags) {
            auto evictSlots16 = order.ReinterpretCast<int16_t>();
            if (!doesEmit && !doesSwapLists) {
                CoopLoadEvictSlices(evictSlots16, ws.p3Evict, p3EvCnt, p3W, totalLruChunks);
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
                DataCopyPad(mhChunk16, wsOrderedG[r],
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
            CoopLoadEvictSlices(evictSlots16, ws.p3Evict, p3EvCnt, p3W, totalLruChunks);

            const uint32_t vAddr = valuesAddr;
            const uint32_t mhAddr0 = vAddr;
            const uint32_t mhAddr1 = vAddr + 256U * 4U;
            auto tmpA = MakeUbTensor<int32_t>(vAddr + 512U * 4U, 512);
            auto tmpF = MakeUbTensor<float>(vAddr + 1024U * 4U, 512);
            Duplicate(MakeUbTensor<int16_t>(mhAddr0, 512), int16_t(0), 512);
            Duplicate(MakeUbTensor<int16_t>(mhAddr1, 512), int16_t(0), 512);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_MTE2>();
            Sync<HardEvent::S_MTE2>();
            const int32_t numT = (misses + 511) / 512;
            const int32_t tn0 = misses < 512 ? misses : 512;
            DataCopyPad(MakeUbTensor<int16_t>(mhAddr0, 512), wsOrderedG[0],
                        DataCopyExtParams{1, uint32_t(tn0 * sizeof(int16_t)), 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            for (int32_t ti = 0; ti < numT; ++ti) {
                const int32_t cur = ti & 1;
                const event_t evCur = cur ? EVENT_ID5 : EVENT_ID4;
                const event_t evNxt = cur ? EVENT_ID4 : EVENT_ID5;
                const int32_t r = ti * 512;
                const int32_t n = misses - r < 512 ? misses - r : 512;
                const int32_t nVec = (n + 63) & ~63;
                if (ti + 1 < numT) {
                    if (ti >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
                    const int32_t nr = r + 512;
                    const int32_t nn = misses - nr < 512 ? misses - nr : 512;
                    DataCopyPad(MakeUbTensor<int16_t>(cur ? mhAddr0 : mhAddr1, 512), wsOrderedG[nr],
                                DataCopyExtParams{1, uint32_t(nn * sizeof(int16_t)), 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }
                WaitFlag<HardEvent::MTE2_V>(evCur);
                const uint32_t curMhAddr = cur ? mhAddr1 : mhAddr0;
                if (n < nVec) {
                    Sync<HardEvent::V_S>();
                    auto *mp = MakeUbPtr<int16_t>(curMhAddr);
                    for (int32_t z = n; z < nVec; ++z) mp[z] = 0;
                    Sync<HardEvent::S_V>();
                }
                Cast(tmpF, MakeUbTensor<int16_t>(curMhAddr, nVec), RoundMode::CAST_NONE, nVec);
                PipeBarrier<PIPE_V>();
                if (ti + 2 < numT) SetFlag<HardEvent::V_MTE2>(evCur);
                Cast(tmpA, tmpF, RoundMode::CAST_RINT, nVec);
                PipeBarrier<PIPE_V>();
                ShiftLeft(tmpA.ReinterpretCast<uint32_t>(), tmpA.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
                PipeBarrier<PIPE_V>();
                Gather(MakeUbTensor<int32_t>(orderAddr + uint32_t(r) * 4U, nVec), keys,
                       tmpA.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
                PipeBarrier<PIPE_V>();
            }
            Sync<HardEvent::V_S>();
            auto *keysPtr = reinterpret_cast<__ubuf__ int32_t *>(keys.GetPhyAddr());
            auto *evPtr = reinterpret_cast<const __ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            auto *shPtr = reinterpret_cast<const __ubuf__ int32_t *>(order.GetPhyAddr());
            if (hot <= hashSize) {
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(keys, globalTags[tagRowBase],
                            DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                ScatterTagsInUb4x(keysPtr, evPtr, shPtr, misses);
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(globalTags[tagRowBase], keys,
                            DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            } else {
                for (int32_t seg = 0; seg < hot; seg += hashSize) {
                    const int32_t segLen = (hot - seg < hashSize) ? (hot - seg) : hashSize;
                    const int32_t segEnd = seg + segLen;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(keys, globalTags[tagRowBase + seg],
                                DataCopyExtParams{1, uint32_t(segLen * sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                    bool dirty = false;
                    for (int32_t i = 0; i < misses; ++i) {
                        const int32_t sl = int32_t(evPtr[i]);
                        if (sl >= seg && sl < segEnd) {
                            keysPtr[sl - seg] = shPtr[i];
                            dirty = true;
                        }
                    }
                    if (dirty) {
                        Sync<HardEvent::S_MTE3>();
                        DataCopyPad(globalTags[tagRowBase + seg], keys,
                                    DataCopyExtParams{1, uint32_t(segLen * sizeof(int32_t)), 0, 0, 0});
                        Sync<HardEvent::MTE3_S>();
                    }
                }
            }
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
        int32_t validRows, int32_t G, int32_t blockDim, int32_t p1Cols, bool hasGroupStarts)
    {
        constexpr uint32_t kAddr = kKeysAddr;
        const uint32_t vAddr = valuesAddr;
        const uint32_t oAddr = orderAddr;
        const uint32_t iAddr = ioAddr;
        const int32_t locHot = hot;
        const int32_t locHashSize = hashSize;
        const int32_t b = GetBlockIdx();
        const int32_t k = blockDim / G;  // >= 2 guaranteed by caller
        const int32_t myGroup = (b < G * k) ? (b / k) : -1;
        const int32_t sub = (myGroup >= 0) ? (b % k) : -1;
        // Discover (myFirst, myEnd) in O(1) from cached groupStarts (order[256..]) before Publish(false) reuses UB.
        int32_t myFirst = 0, myEnd = 0;
        if (myGroup >= 0) {
            if (!d.pRequests) {
                myFirst = myGroup;
                myEnd = myGroup + 1;
            } else if (hasGroupStarts) {
                auto *gsPtr = MakeUbPtr<const int32_t>(oAddr + 256U * 4U);
                myFirst = gsPtr[myGroup];
                myEnd = gsPtr[myGroup + 1];
            } else {
                FindGroupBounds(validRows, myGroup, validRows <= 2 * kTile, myFirst, myEnd);
            }
        }

        // Clear any graph-padding rows [validRows..rows) across all cores.
        for (int32_t r = validRows + b; r < rows; r += blockDim) {
            ResetGroupState();
            first = r;
            end = r + 1;
            Publish(false);
        }

        // Compute compact 64-byte GM workspace addresses (replaces 512B CoopGroupWorkspace).
        const ResolverArch22CoopWsLayout wsLayout = resolver_arch22_coop_ws_layout(
            uint64_t(locHot), uint64_t(locHashSize), uint64_t(blockDim));
        const uint64_t wsBase = myGroup >= 0 ? (d.pWorkspace + uint64_t(myGroup) * d.coopGroupStrideBytes) : 0ULL;

        CoopWsAddrs ws;
        ws.keys    = wsBase + wsLayout.keys_off;
        ws.values  = wsBase + wsLayout.values_off;
        ws.ordered = wsBase + wsLayout.ordered_off;
        ws.bitmap  = wsBase + wsLayout.bitmap_off;
        ws.p2Hits  = wsBase + wsLayout.p2_hits_off;
        ws.p3Evict = wsBase + wsLayout.p3_evict_off;
        ws.p3Hits  = wsBase + wsLayout.p3_hits_off;
        ws.meta    = wsBase + wsLayout.meta_off;

        auto *ioPtr = MakeUbPtr<int32_t>(iAddr);
        auto *ordI32Ptr = MakeUbPtr<const int32_t>(oAddr);

        bool groupActive = false;
        if (myGroup >= 0) {
            ResetGroupState();
            first = myFirst;
            end = myEnd;
            const bool valid = BindRow(first, validRows);
            const bool inBounds = valid && request >= 0 && request < int32_t(d.sourceRows) &&
                                  state >= 0 && state < int32_t(d.residentRows);
            if (!inBounds) {
                if (sub == 0) {
                    error = -1;
                    Publish(!valid ? false : true);
                    ioPtr[0] = int32_t(1);  // GROUP_DONE
                    for (int32_t j = 1; j < 8; ++j) ioPtr[j] = int32_t(0);
                    Sync<HardEvent::S_MTE3>();
                    DataCopyPad(MakeGmTensor<int32_t>(ws.meta)[0], MakeUbTensor<int32_t>(iAddr, 8),
                                DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                    Sync<HardEvent::MTE3_S>();
                }
            } else {
                groupActive = true;
            }
        }

        // STEP 1A: Parallel 512-tile translation across all k cores.
        const bool canWaveCold = (blockDim * 8 <= locHot) && (blockDim * 8 <= orderWords);
        auto wsWaveColdG = MakeGmTensor<int32_t>(d.pWorkspace + wsLayout.p2_hits_off);
        int32_t coldCntSub = 0;
        if (groupActive) {
            const int32_t totalTiles = (end - first) * (topk / 512);
            const int32_t tStart = (sub * totalTiles) / k;
            const int32_t tEnd = ((sub + 1) * totalTiles) / k;
            coldCntSub = TranslateTiles512Vec(tStart, tEnd, p1Cols);
        }
        if (canWaveCold) {
            ioPtr[0] = groupActive ? coldCntSub : int32_t(0);
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(wsWaveColdG[b * 8], MakeUbTensor<int32_t>(iAddr, 8),
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        } else if (groupActive) {
            ioPtr[0] = coldCntSub;
            Sync<HardEvent::S_MTE3>();
            DataCopyPad(MakeGmTensor<int32_t>(ws.meta)[kResolverArch22MetaZone1Off + sub * kResolverArch22MetaSlotWords],
                        MakeUbTensor<int32_t>(iAddr, 8),
                        DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>();
        }

        // ==================== BARRIER 1 ====================
        SyncAll<true>();

        int32_t myGroupCold = 0;
        if (canWaveCold) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(MakeUbTensor<int32_t>(oAddr, uint32_t(blockDim * 8)), wsWaveColdG[0],
                        DataCopyExtParams{1, uint32_t(blockDim * 8 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            int32_t totalWaveCold = 0;
            for (int32_t g = 0; g < G; ++g) {
                int32_t gCold = 0;
                const int32_t bStart = g * k;
                for (int32_t s = 0; s < k; ++s) {
                    gCold += ordI32Ptr[(bStart + s) * 8];
                }
                totalWaveCold += gCold;
                if (g == myGroup) myGroupCold = gCold;
            }
            if (totalWaveCold == 0) {
                if (groupActive) {
                    auto dummyEv = MakeUbTensor<int16_t>(oAddr, uint32_t(orderWords) * 2U);
                    CoopEmitRows(first + sub, k, first, end, 0, 0, true, dummyEv);
                }
                return;
            }
        }

        // STEP 1B: Leader (sub == 0) builds cold hash table; workers (sub > 0) prefetch globalTags chunk 0.
        // Aim for kResolverArch22Step2ChunksPerCore chunks/core (double buffering) up to kResolverArch22MaxStep2Cores.
        const int32_t totalTagChunks = locHot / int32_t(kResolverArch22VecChunk);
        const int32_t s2Div = totalTagChunks / int32_t(kResolverArch22Step2ChunksPerCore);
        const int32_t s2Target = s2Div > 1 ? s2Div : 1;
        const int32_t s2MaxK = s2Target < int32_t(kResolverArch22MaxStep2Cores)
            ? s2Target : int32_t(kResolverArch22MaxStep2Cores);
        const int32_t s2K = k < s2MaxK ? k : s2MaxK;
        const int32_t s2Q = s2K > 0 ? (totalTagChunks / s2K) : 0;
        const int32_t s2Rem = s2K > 0 ? (totalTagChunks % s2K) : 0;
        const int32_t numMyChunks = (groupActive && sub >= 0 && sub < s2K) ? (s2Q + (sub < s2Rem ? 1 : 0)) : 0;
        const int32_t myChunkOffset = (groupActive && sub >= 0 && sub < s2K)
            ? (sub < s2Rem ? sub * (s2Q + 1) : s2Rem * (s2Q + 1) + (sub - s2Rem) * s2Q) : 0;
        bool workerPrefetchedTag0 = false;
        const int64_t tagRowBase = groupActive ? (int64_t(state) * locHot) : 0;

        if (groupActive && sub == 0) {
            auto wsMetaG = MakeGmTensor<int32_t>(ws.meta);
            if (canWaveCold) {
                references = myGroupCold;
            } else {
                DataCopyPad(MakeUbTensor<int32_t>(oAddr, uint32_t(k * kResolverArch22MetaSlotWords)),
                            wsMetaG[kResolverArch22MetaZone1Off],
                            DataCopyExtParams{1, uint32_t(k * kResolverArch22MetaSlotWords * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                int32_t totalColdRefs = 0;
                for (int32_t s = 0; s < k; ++s) {
                    totalColdRefs += ordI32Ptr[s * int32_t(kResolverArch22MetaSlotWords)];
                }
                references = totalColdRefs;
            }
            if (references == 0) {
                ioPtr[0] = int32_t(2);  // FAST_ALL_RESIDENT
                for (int32_t j = 1; j < 8; ++j) ioPtr[j] = int32_t(0);
                Sync<HardEvent::S_MTE3>();
                DataCopyPad(wsMetaG[0], MakeUbTensor<int32_t>(iAddr, 8),
                            DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            } else {
                BuildColdHashTableVec();
                // The merge scratch is sized for maxUnionRows, which may be smaller than hot.
                if (!error && uniqueCold > int32_t(d.maxUnionRows)) {
                    error = uniqueCold;
                }
                ioPtr[0] = error ? int32_t(-1) : int32_t(0);
                ioPtr[1] = references;
                ioPtr[2] = uniqueCold;
                ioPtr[3] = int32_t(0);
                ioPtr[4] = int32_t(0);
                ioPtr[5] = int32_t(1);
                ioPtr[6] = error;
                ioPtr[7] = int32_t(0);
                Sync<HardEvent::S_MTE3>();
                if (!error) {
                    DataCopyPad(MakeGmTensor<int32_t>(ws.keys)[0], MakeUbTensor<int32_t>(kAddr, uint32_t(locHashSize)),
                                DataCopyExtParams{1, uint32_t(locHashSize * sizeof(int32_t)), 0, 0, 0});
                    if (uniqueCold > 0) {
                        DataCopyPad(MakeGmTensor<int16_t>(ws.ordered)[0], MakeUbTensor<int16_t>(vAddr, uint32_t(valuesBytes >> 1)),
                                    DataCopyExtParams{1, uint32_t(uniqueCold * sizeof(int16_t)), 0, 0, 0});
                    }
                }
                DataCopyPad(wsMetaG[0], MakeUbTensor<int32_t>(iAddr, 8),
                            DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0});
                Sync<HardEvent::MTE3_S>();
            }
        } else if (groupActive && sub > 0 && numMyChunks > 0) {
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(MakeUbTensor<int32_t>(oAddr, 512),
                        MakeGmTensor<int32_t>(d.pTags)[tagRowBase + int64_t(myChunkOffset) * 512],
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
            DataCopyPad(MakeUbTensor<int32_t>(iAddr, 8), MakeGmTensor<int32_t>(ws.meta)[0],
                        DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            groupState = ioPtr[0];
            references = ioPtr[1];
            uniqueCold = ioPtr[2];
            error = ioPtr[6];
        }
        if (groupActive && groupState == 0) {
            CoopScanTagsVec(ws, tagRowBase, sub, s2K, myChunkOffset, numMyChunks, workerPrefetchedTag0);
        }

        // ==================== BARRIER 3 ====================
        SyncAll<true>();

        // STEP 3: Leader merges tag hits & extracts misses; workers (1..p3W) partition LRU in parallel.
        // Aim for kResolverArch22Step3ChunksPerWorker chunks/worker up to kResolverArch22MaxStep3Workers.
        const int32_t totalLruChunks = locHot / int32_t(kResolverArch22VecChunk);
        const int32_t p3Div = totalLruChunks / int32_t(kResolverArch22Step3ChunksPerWorker);
        const int32_t p3Target = p3Div > 1 ? p3Div : 1;
        const int32_t p3Cap = p3Target < int32_t(kResolverArch22MaxStep3Workers)
            ? p3Target : int32_t(kResolverArch22MaxStep3Workers);
        const int32_t p3W = (k >= 2) ? ((k - 1 < p3Cap) ? (k - 1) : p3Cap) : 0;
        bool lruInUb = false;
        int32_t lruSubHits = 0, lruSubEvict = 0;
        if (groupActive && groupState == 0) {
            if (sub == 0) {
                CoopMergeAndExtractMisses(ws, s2K, s2Q, s2Rem);
            } else if (sub >= 1 && sub <= p3W) {
                CoopPartitionLruWorker(ws, sub - 1, p3W, totalLruChunks, lruInUb, lruSubHits, lruSubEvict);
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
            auto dummyEv = MakeUbTensor<int16_t>(oAddr, uint32_t(orderWords) * 2U);
            CoopEmitRows(first + sub, k, first, end, 0, 0, true, dummyEv);
            return;
        }

        constexpr int32_t kMetaSlotW = int32_t(kResolverArch22MetaSlotWords);
        auto wsMetaG = MakeGmTensor<int32_t>(ws.meta);
        DataCopyPad(MakeUbTensor<int32_t>(iAddr, 8), wsMetaG[0],
                    DataCopyExtParams{1, uint32_t(8 * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(MakeUbTensor<int32_t>(iAddr + uint32_t(kMetaSlotW) * 4U, uint32_t(p3W * kMetaSlotW)),
                    wsMetaG[kResolverArch22MetaZone2Off],
                    DataCopyExtParams{1, uint32_t(p3W * kMetaSlotW * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        const int32_t totalHits = ioPtr[4];
        misses = ioPtr[5];
        int32_t sumHits = 0, sumEvict = 0, sumErr = 0;
        int32_t p3EvCnt[kResolverArch22MaxStep3Workers], p3HtCnt[kResolverArch22MaxStep3Workers];
        for (int32_t w = 0; w < p3W; ++w) {
            const int32_t hW = ioPtr[kMetaSlotW + w * kMetaSlotW + 0];
            const int32_t eW = ioPtr[kMetaSlotW + w * kMetaSlotW + 1];
            const int32_t rW = ioPtr[kMetaSlotW + w * kMetaSlotW + 2];
            p3HtCnt[w] = hW;
            p3EvCnt[w] = eW;
            sumHits += hW;
            sumEvict += eW;
            sumErr += rW;
        }
        const bool lruCorrupt = (sumErr != 0 || sumHits != totalHits || sumEvict != locHot - totalHits);
        const bool unionOverflow = (int64_t(totalHits) + int64_t(misses) > int64_t(d.maxUnionRows) ||
                                    totalHits + misses > locHot);
        if (lruCorrupt || unionOverflow) {
            if (sub == 0) {
                error = lruCorrupt ? -1 : (totalHits + misses);
                Publish(true);
            }
            return;
        }

        const int32_t remaining = locHot - totalHits - misses;
        const int32_t groupRows = end - first;
        if (sub >= 1 && sub <= p3W) {
            CoopWriteLruSlice(ws, sub - 1, p3W, totalLruChunks, remaining,
                              lruInUb, lruSubHits, lruSubEvict, p3EvCnt, p3HtCnt);
        }

        const bool hasSwap = (misses > 0);
        const bool doesSwapLists = (sub == 0 && hasSwap);
        const int32_t tagCore = (k >= 2 && misses >= int32_t(3 * kResolverArch22VecChunk)) ? 1 : 0;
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
                DataCopyPad(MakeUbTensor<int16_t>(vAddr, uint32_t(locHashSize)), MakeGmTensor<int16_t>(ws.values)[0],
                            DataCopyExtParams{1, uint32_t(locHashSize * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
            }
            auto evictSlots16 = MakeUbTensor<int16_t>(oAddr, uint32_t(orderWords) * 2U);
            CoopLoadEvictSlices(evictSlots16, ws.p3Evict, p3EvCnt, p3W, totalLruChunks);
            CoopEmitRows(myEmitStart, myEmitStep, first, end, references, misses, false, evictSlots16);
        }
        if (doesSwapLists) {
            CoopEmitSwapListsVec(ws, doesEmit, p3EvCnt, p3W, totalLruChunks);
        }
        if (doesUpdateTags) {
            CoopUpdateGlobalTags(ws, tagRowBase, sub, doesEmit, doesSwapLists,
                                 p3EvCnt, p3W, totalLruChunks);
        }
    }

    // 100% vectorized, zero-SyncAll, zero-GM-workspace single-core-per-group fast path
    // used by ProcessCoopEntry() when concurrency saturates the chip (G * kMinCoopCores > blockDim).
    // Shares TranslateBlock128TileVec, ComputeHashVec, VecHash2ProbeCold, BatchInsertOrdered*,
    // VecHash2ProbeTags, PartitionLru512Vec, and CoopEmitRows(first, 1, ...) with multi-core!
    __aicore__ __attribute__((noinline)) void ProcessSingleGroupVec(int32_t p1Cols)
    {
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
        auto extra = ExtraT();
        const int32_t groupRows = end - first;
        const int32_t hSize = hashSize;
        const int64_t tagRowBase = int64_t(state) * hot;
        const int64_t lruRowBase = int64_t(state) * hot;
        const int64_t swapBase = int64_t(first) * topk;

        // PHASE 1A: Shared 512-wide double-buffered page-table translation
        references = TranslateTiles512Vec(0, groupRows * (topk / 512), p1Cols);
        Sync<HardEvent::MTE3_MTE2>();
        if (references == 0) {
            auto dummyEv = order.ReinterpretCast<int16_t>();
            CoopEmitRows(first, 1, first, end, 0, 0, true, dummyEv);
            return;
        }

        // PHASE 1B: Shared 1024/512-wide double-buffered cold-token union -> keys[] + ordered in values[]
        BuildColdHashTableVec();
        Sync<HardEvent::MTE3_MTE2>();
        // Check the union before copying it to the bounded orderedSave16 buffer.
        if (error || uniqueCold > int32_t(d.maxUnionRows)) {
            if (!error) error = uniqueCold;
            Publish(true);
            return;
        }
        // Preserve ordered[0..uniqueCold) in extra[0] while Phase 2 writes hit slots into values[].
        auto orderedSave16 = extra[0].ReinterpretCast<int16_t>();
        CopyInt16Fast(reinterpret_cast<__ubuf__ int16_t *>(orderedSave16.GetPhyAddr()),
                      reinterpret_cast<const __ubuf__ int16_t *>(values.GetPhyAddr()), uniqueCold);

        // =====================================================================
        // PHASE 2: 512-wide double-buffered VecHash2ProbeTags in order[0..kHitBmOff)
        //          + hitBitmap at order[kHitBmOff] + miss rank + swapHostG writeback
        // =====================================================================
        constexpr int32_t p2Chunk = int32_t(kResolverArch22VecChunk);
        constexpr int32_t p2MaskWords = (p2Chunk / 16) / 2;
        constexpr int32_t kP2MaskOff = 15 * p2Chunk;
        constexpr int32_t kP2MaskCount = 6;
        constexpr int32_t kHitBmOff = int32_t(kResolverArch22HitBitmapOffset);
        static_assert(kP2MaskOff + kP2MaskCount * p2MaskWords <= kHitBmOff,
                      "Phase 2 masks overlap the hit bitmap");
        constexpr int32_t kMaxHitBmWords = ((int32_t(kResolverArch22CoopMaxHotSlots) + 255) / 256) * 8;
        static_assert(kHitBmOff + kMaxHitBmWords <= int32_t(kResolverArch22CoopMinOrderWords),
                      "ProcessSingleGroupVec hitBitmap exceeds kResolverArch22CoopMinOrderWords");
        const int32_t hitBitmapWords = (hot + 255) / 256 * 8;
        auto hitBitmap = order[kHitBmOff].ReinterpretCast<uint32_t>();
        int32_t totalHits = 0;
        {
            auto globalTags = MakeGmTensor<int32_t>(d.pTags);
            const uint32_t oAddr = orderAddr;
            constexpr uint32_t p2ChunkB = uint32_t(p2Chunk) * 4U;
            constexpr uint32_t p2MaskB = uint32_t(p2MaskWords) * 4U;
            Duplicate(values, int16_t(-1), hSize);
            auto *bmPtr = MakeUbPtr<uint32_t>(oAddr + uint32_t(kHitBmOff) * 4U);
            for (int32_t w = 0; w < hitBitmapWords; ++w) bmPtr[w] = uint32_t(0);
            const uint32_t tagAddr0 = oAddr + 0U * p2ChunkB;
            const uint32_t tagAddr1 = oAddr + 1U * p2ChunkB;
            auto tSafe      = MakeUbTensor<int32_t>(oAddr + 2U * p2ChunkB, p2Chunk);
            auto tA         = MakeUbTensor<int32_t>(oAddr + 3U * p2ChunkB, p2Chunk);
            auto tB         = MakeUbTensor<int32_t>(oAddr + 4U * p2ChunkB, p2Chunk);
            auto tH0        = MakeUbTensor<int32_t>(oAddr + 5U * p2ChunkB, p2Chunk);
            auto tK0        = MakeUbTensor<int32_t>(oAddr + 6U * p2ChunkB, p2Chunk);
            auto tH1        = MakeUbTensor<int32_t>(oAddr + 7U * p2ChunkB, p2Chunk);
            auto tTmp1      = MakeUbTensor<int32_t>(oAddr + 8U * p2ChunkB, p2Chunk);
            auto tTmp2      = MakeUbTensor<int32_t>(oAddr + 9U * p2ChunkB, p2Chunk);
            auto floats     = MakeUbTensor<float>(oAddr + 10U * p2ChunkB, p2Chunk);
            auto idxTile    = MakeUbTensor<int32_t>(oAddr + 11U * p2ChunkB, p2Chunk);
            auto fSafe      = MakeUbTensor<float>(oAddr + 12U * p2ChunkB, p2Chunk);
            auto tZeros     = MakeUbTensor<int32_t>(oAddr + 13U * p2ChunkB, p2Chunk);
            auto collOutBuf = MakeUbTensor<int32_t>(oAddr + 14U * p2ChunkB, p2Chunk);
            const uint32_t mOffB = oAddr + uint32_t(kP2MaskOff) * 4U;
            auto vPosMask = MakeUbTensor<uint8_t>(mOffB + 0U * p2MaskB, p2MaskB);
            auto vExact0  = MakeUbTensor<uint8_t>(mOffB + 1U * p2MaskB, p2MaskB);
            auto vColl0   = MakeUbTensor<uint8_t>(mOffB + 2U * p2MaskB, p2MaskB);
            auto vExact1  = MakeUbTensor<uint8_t>(mOffB + 3U * p2MaskB, p2MaskB);
            auto vColl1   = MakeUbTensor<uint8_t>(mOffB + 4U * p2MaskB, p2MaskB);
            auto vTmpMask = MakeUbTensor<uint8_t>(mOffB + 5U * p2MaskB, p2MaskB);

            CreateVecIndex(idxTile, int32_t(0), uint32_t(p2Chunk));
            Duplicate(tZeros, int32_t(0), p2Chunk);
            PipeBarrier<PIPE_V>();
            GatherMaskParams gParams;
            gParams.repeatTimes = 1;
            gParams.src0BlockStride = 1;
            gParams.src0RepeatStride = 8;
            gParams.src1RepeatStride = 8;

            const int32_t tagChunks = hot / p2Chunk;
            auto *keysPtr = MakeUbPtr<const int32_t>(kKeysAddr);
            auto *valuesPtr = MakeUbPtr<int16_t>(valuesAddr);

            Sync<HardEvent::S_MTE2>();
            Sync<HardEvent::V_MTE2>();
            // Scan chunks in REVERSE slot order (tagChunks-1 down to 0) and hits in reverse order
            // within each chunk: smaller slots always overwrite larger slots -> 100% branchless
            // valuesPtr[h] writes (zero read-compare-branch!) AND direct 16-word vExact0 bitmap copy!
            DataCopyPad(MakeUbTensor<int32_t>(tagAddr0, p2Chunk), globalTags[tagRowBase + int64_t(tagChunks - 1) * p2Chunk],
                        DataCopyExtParams{1, p2ChunkB, 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            const int32_t mask = int32_t(hashMask);
            const bool pow2 = isPow2Hash;
            for (int32_t ci = 0; ci < tagChunks; ++ci) {
                const int32_t cur = ci & 1;
                const event_t evCur = cur ? EVENT_ID5 : EVENT_ID4;
                const event_t evNxt = cur ? EVENT_ID4 : EVENT_ID5;
                const int32_t c = tagChunks - 1 - ci;
                const int32_t base = c * p2Chunk;
                if (ci + 1 < tagChunks) {
                    if (ci >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
                    DataCopyPad(MakeUbTensor<int32_t>(cur ? tagAddr0 : tagAddr1, p2Chunk),
                                globalTags[tagRowBase + int64_t(c - 1) * p2Chunk],
                                DataCopyExtParams{1, p2ChunkB, 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }
                WaitFlag<HardEvent::MTE2_V>(evCur);
                const LocalTensor<int32_t> curTags = MakeUbTensor<int32_t>(cur ? tagAddr1 : tagAddr0, p2Chunk);
                Cast(floats, curTags, RoundMode::CAST_NONE, p2Chunk);
                Max(tSafe, curTags, tZeros, p2Chunk);
                PipeBarrier<PIPE_V>();
                if (ci + 2 < tagChunks) SetFlag<HardEvent::V_MTE2>(evCur);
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
                        auto *hPtr = reinterpret_cast<const __ubuf__ uint32_t *>(tTmp1.GetPhyAddr());
                        auto *pPtr = reinterpret_cast<const __ubuf__ int32_t *>(tTmp2.GetPhyAddr());
                        const int64_t eN = int64_t(exactCnt);
                        totalHits += int32_t(eN);
                        int64_t i = eN - 1;
                        for (; i >= 3; i -= 4) {
                            valuesPtr[uint64_t(hPtr[i])]     = int16_t(base + pPtr[i]);
                            valuesPtr[uint64_t(hPtr[i - 1])] = int16_t(base + pPtr[i - 1]);
                            valuesPtr[uint64_t(hPtr[i - 2])] = int16_t(base + pPtr[i - 2]);
                            valuesPtr[uint64_t(hPtr[i - 3])] = int16_t(base + pPtr[i - 3]);
                        }
                        for (; i >= 0; --i) {
                            valuesPtr[uint64_t(hPtr[i])] = int16_t(base + pPtr[i]);
                        }
                    }
                    if (coll1Cnt > 0) {
                        auto *cHostPtr = reinterpret_cast<const __ubuf__ uint32_t *>(collOutBuf.GetPhyAddr());
                        auto *cPosPtr = reinterpret_cast<const __ubuf__ int32_t *>(tA.GetPhyAddr());
                        auto *cH1Ptr = reinterpret_cast<const __ubuf__ uint32_t *>(tB.GetPhyAddr());
                        const int64_t cN = int64_t(coll1Cnt);
                        if (pow2) {
                            auto *kU32 = MakeUbPtr<const uint32_t>(kKeysAddr);
                            const uint64_t mask64 = uint64_t(hashMask);
                            constexpr uint32_t kEmpty = 0xFFFFFFFFU;
                            for (int64_t i = cN - 1; i >= 0; --i) {
                                const uint32_t host = cHostPtr[i];
                                uint64_t h = (uint64_t(cH1Ptr[i]) + 1ULL) & mask64;
                                int64_t found = -1;
                                uint64_t rem = mask64 + 1ULL;
                                do {
                                    const uint32_t key = kU32[h];
                                    if (key == host) { found = int64_t(h); break; }
                                    if (key == kEmpty) break;
                                    h = (h + 1ULL) & mask64;
                                } while (--rem);
                                if (found >= 0) {
                                    const int32_t local = cPosPtr[i];
                                    bmChunk[local >> 5] |= (uint32_t(1) << (local & 31));
                                    ++totalHits;
                                    valuesPtr[uint64_t(found)] = int16_t(base + local);
                                }
                            }
                        } else {
                            for (int64_t i = cN - 1; i >= 0; --i) {
                                int32_t hStart = int32_t(cH1Ptr[i]) + 1;
                                if (hStart == hSize) hStart = 0;
                                const int32_t found = LookupFindAt(int32_t(cHostPtr[i]), hStart, keysPtr, hSize);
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
        // order[0..kHitBmOff) is 100% free (hitBitmap sits at order[kHitBmOff]).
        {
            auto swapHostG = MakeGmTensor<int32_t>(d.pSwapHost);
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
                const uint32_t oAddr = orderAddr;
                auto h32  = MakeUbTensor<int32_t>(oAddr, 512);
                auto hOff = MakeUbTensor<int32_t>(oAddr + 512U * 4U, 512);
                auto vF   = MakeUbTensor<float>(oAddr + 1024U * 4U, 512);
                const uint32_t swAddr0 = oAddr + 1536U * 4U;
                const uint32_t swAddr1 = oAddr + 2048U * 4U;
                int32_t bi = 0;
                Sync<HardEvent::S_V>();
                for (int32_t off = 0; off < uniqueCold; off += 512, ++bi) {
                    const int32_t n = uniqueCold - off < 512 ? uniqueCold - off : 512;
                    const int32_t nVec = (n + 63) & ~63;
                    const int32_t cur = bi & 1;
                    const event_t swEvCur = cur ? EVENT_ID3 : EVENT_ID2;
                    if (bi >= 2) {
                        WaitFlag<HardEvent::MTE3_V>(swEvCur);
                    }
                    const LocalTensor<int32_t> curSw = MakeUbTensor<int32_t>(cur ? swAddr1 : swAddr0, 512);
                    Cast(vF, MakeUbTensor<int16_t>(extraAddr + uint32_t(off) * 2U, nVec), RoundMode::CAST_NONE, nVec);
                    PipeBarrier<PIPE_V>();
                    Cast(h32, vF, RoundMode::CAST_RINT, nVec);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(hOff.ReinterpretCast<uint32_t>(), h32.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
                    PipeBarrier<PIPE_V>();
                    Gather(curSw, keys, hOff.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_MTE3>();
                    DataCopyPad(swapHostG[swapBase + off], curSw,
                                DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
                    SetFlag<HardEvent::MTE3_V>(swEvCur);
                }
                int32_t i = 0;
                for (; i + 3 < uniqueCold; i += 4) {
                    valuesPtr[int32_t(ordPtr[i])]     = int16_t(-(i + 2));
                    valuesPtr[int32_t(ordPtr[i + 1])] = int16_t(-(i + 3));
                    valuesPtr[int32_t(ordPtr[i + 2])] = int16_t(-(i + 4));
                    valuesPtr[int32_t(ordPtr[i + 3])] = int16_t(-(i + 5));
                }
                for (; i < uniqueCold; ++i) valuesPtr[int32_t(ordPtr[i])] = int16_t(-(i + 2));
                if (bi >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                if (bi >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                Sync<HardEvent::V_S>();
                mFound = uniqueCold;
            } else {
                const uint32_t oAddr = orderAddr;
                auto h32       = MakeUbTensor<int32_t>(oAddr, 512);
                auto hOff      = MakeUbTensor<int32_t>(oAddr + 512U * 4U, 512);
                auto vGathered = MakeUbTensor<int16_t>(oAddr + 1024U * 4U, 512);
                auto vF        = MakeUbTensor<float>(oAddr + 1536U * 4U, 512);
                auto hFiltered = MakeUbTensor<uint16_t>(oAddr + 2048U * 4U, 512);
                auto hMiss32   = MakeUbTensor<int32_t>(oAddr + 2560U * 4U, 512);
                auto vNegMask  = MakeUbTensor<uint8_t>(oAddr + 3072U * 4U, 64);
                const uint32_t swAddr0 = oAddr + 3584U * 4U;
                const uint32_t swAddr1 = oAddr + 4096U * 4U;
                GatherMaskParams gm16, gm32;
                gm16.repeatTimes = 1; gm16.src0BlockStride = 1; gm16.src0RepeatStride = 8; gm16.src1RepeatStride = 8;
                gm32.repeatTimes = 1; gm32.src0BlockStride = 1; gm32.src0RepeatStride = 8; gm32.src1RepeatStride = 8;
                int32_t swToggle = 0;
                const int32_t vecU = (uniqueCold / 512) * 512;
                Sync<HardEvent::S_V>();
                for (int32_t off = 0; off < vecU; off += 512) {
                    const uint64_t cnt16 = FilterMissSlots512Vec(
                        hFiltered, h32, vNegMask, MakeUbTensor<int16_t>(extraAddr + uint32_t(off) * 2U, 512),
                        hOff, vGathered, vF, gm16);
                    if (cnt16 > 0) {
                        const int32_t n = int32_t(cnt16);
                        const int32_t nVec = (n + 63) & ~63;
                        const int32_t cur = swToggle & 1;
                        const event_t swEvCur = cur ? EVENT_ID3 : EVENT_ID2;
                        uint64_t cnt32 = 0;
                        Duplicate(hMiss32, int32_t(0), nVec);
                        PipeBarrier<PIPE_V>();
                        GatherMask(hMiss32, h32, vNegMask.ReinterpretCast<uint32_t>(), true, uint32_t(512), gm32, cnt32);
                        PipeBarrier<PIPE_V>();
                        ShiftLeft(hOff.ReinterpretCast<uint32_t>(), hMiss32.ReinterpretCast<uint32_t>(), uint32_t(2), nVec);
                        PipeBarrier<PIPE_V>();
                        if (swToggle >= 2) {
                            WaitFlag<HardEvent::MTE3_V>(swEvCur);
                        }
                        ++swToggle;
                        const LocalTensor<int32_t> curSw = MakeUbTensor<int32_t>(cur ? swAddr1 : swAddr0, 512);
                        Gather(curSw, keys, hOff.ReinterpretCast<uint32_t>(), 0, uint32_t(nVec));
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_MTE3>();
                        DataCopyPad(swapHostG[swapBase + mFound], curSw,
                                    DataCopyExtParams{1, uint32_t(n * sizeof(int32_t)), 0, 0, 0});
                        SetFlag<HardEvent::MTE3_V>(swEvCur);

                        Sync<HardEvent::V_S>();
                        auto *hfPtr = MakeUbPtr<const int16_t>(oAddr + 2048U * 4U);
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
                        Sync<HardEvent::S_V>();
                    }
                }
                if (swToggle >= 1) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                if (swToggle >= 2) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                Sync<HardEvent::V_S>();
                // Tail [vecU..uniqueCold)
                if (vecU < uniqueCold) {
                    auto swTail = MakeUbTensor<int32_t>(swAddr0, 512);
                    auto *swPtr = MakeUbPtr<int32_t>(swAddr0);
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
        if (int64_t(totalHits) + int64_t(misses) > int64_t(d.maxUnionRows) || totalHits + misses > hot) {
            error = totalHits + misses;
            Publish(true);
            return;
        }

        // =====================================================================
        // PHASE 3: 512-wide double-buffered PartitionLru512Vec -> direct globalLru
        //   Reuse the phase 2 tiles below the live bitmap. This leaves all of
        //   extra[] for hits when the two LRU lists cannot share keys[].
        // =====================================================================
        const bool lruSplitsInKeys = (hot <= hSize);
        auto evictFull16 = keys[0].ReinterpretCast<int16_t>();
        auto hitsFull16 = lruSplitsInKeys ? keys[hot / 2].ReinterpretCast<int16_t>()
                                          : extra.ReinterpretCast<int16_t>();
        const int32_t evCap = lruSplitsInKeys ? hot : (hSize * 2);
        const int32_t htCap = lruSplitsInKeys ? hot : extraWords * 2;
        const int32_t maxAllowedHits = totalHits < htCap ? totalHits : htCap;
        auto globalLru = MakeGmTensor<int16_t>(d.pLru);
        bool lruOverflow = false;
        int32_t hits = 0, evictCnt = 0;
        {
            auto globalTags = MakeGmTensor<int32_t>(d.pTags);
            const uint32_t oAddr = orderAddr;
            constexpr int32_t p3Chunk = int32_t(kResolverArch22VecChunk);
            constexpr uint32_t p3ChunkB16 = uint32_t(p3Chunk) * 2U;
            static_assert(4128 + 32 <= int32_t(kResolverArch22LruVecExtraWords) &&
                              int32_t(kResolverArch22LruVecExtraWords) <= kHitBmOff,
                          "PartitionLru512Vec scratch overlaps the hit bitmap");
            auto hitBitmap16 = MakeUbTensor<uint16_t>(oAddr + uint32_t(kHitBmOff) * 4U, uint32_t(hitBitmapWords) * 2U);
            const uint32_t lruAddr0 = oAddr;
            const uint32_t lruAddr1 = oAddr + 256U * 4U;
            auto slot32    = MakeUbTensor<int32_t>(oAddr + 512U * 4U, p3Chunk);
            auto tmp32     = MakeUbTensor<int32_t>(oAddr + 1024U * 4U, p3Chunk);
            auto byteOff   = MakeUbTensor<int32_t>(oAddr + 1536U * 4U, p3Chunk);
            auto slotF     = MakeUbTensor<float>(oAddr + 2048U * 4U, p3Chunk);
            auto w16       = MakeUbTensor<uint16_t>(oAddr + 2560U * 4U, p3Chunk);
            auto b16       = MakeUbTensor<uint16_t>(oAddr + 2816U * 4U, p3Chunk);
            auto hitOut16  = MakeUbTensor<uint16_t>(oAddr + 3072U * 4U, p3Chunk);
            auto missOut16 = MakeUbTensor<uint16_t>(oAddr + 3328U * 4U, p3Chunk);
            auto minV      = MakeUbTensor<int16_t>(oAddr + 3584U * 4U, p3Chunk);
            auto maxV      = MakeUbTensor<int16_t>(oAddr + 3840U * 4U, p3Chunk);
            auto hitMask   = MakeUbTensor<uint8_t>(oAddr + 4096U * 4U, 64);
            auto missMask  = MakeUbTensor<uint8_t>(oAddr + 4112U * 4U, 64);
            auto bitLut16  = MakeUbTensor<uint16_t>(oAddr + 4128U * 4U, 16);
            auto *lutPtr = MakeUbPtr<uint16_t>(oAddr + 4128U * 4U);
            for (int32_t bi = 0; bi < 16; ++bi) lutPtr[bi] = uint16_t(1U << bi);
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

            Sync<HardEvent::S_MTE2>();
            DataCopyPad(MakeUbTensor<int16_t>(lruAddr0, p3Chunk), globalLru[lruRowBase],
                        DataCopyExtParams{1, p3ChunkB16, 0, 0, 0},
                        DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            for (int32_t c = 0; c < lruChunks; ++c) {
                const int32_t cur = c & 1;
                const event_t evCur = cur ? EVENT_ID5 : EVENT_ID4;
                const event_t evNxt = cur ? EVENT_ID4 : EVENT_ID5;
                if (c + 1 < lruChunks) {
                    if (c >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
                    DataCopyPad(MakeUbTensor<int16_t>(cur ? lruAddr0 : lruAddr1, p3Chunk),
                                globalLru[lruRowBase + (c + 1) * p3Chunk],
                                DataCopyExtParams{1, p3ChunkB16, 0, 0, 0},
                                DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(evNxt);
                }
                WaitFlag<HardEvent::MTE2_V>(evCur);
                uint64_t hitCnt = 0, missCnt = 0;
                PartitionLru512Vec(
                    MakeUbTensor<int16_t>(cur ? lruAddr1 : lruAddr0, p3Chunk),
                    hitBitmap16, bitLut16, slot32, tmp32, byteOff, slotF,
                    w16, b16, hitOut16, missOut16, minV, maxV, hitMask, missMask,
                    gParams16, hitCnt, missCnt);
                if (c + 2 < lruChunks) SetFlag<HardEvent::V_MTE2>(evCur);
                const int32_t hc = int32_t(hitCnt);
                const int32_t mc = int32_t(missCnt);
                if (hc > 0 || mc > 0) {
                    Sync<HardEvent::V_S>();
                    if (hc > 0) {
                        if (hits + hc > maxAllowedHits) {
                            lruOverflow = true;
                        } else {
                            CopyInt16Fast(htDst + hits, reinterpret_cast<const __ubuf__ int16_t *>(hitOut16.GetPhyAddr()), hc);
                            hits += hc;
                        }
                    }
                    if (mc > 0) {
                        if (evictCnt + mc > evCap) {
                            lruOverflow = true;
                        } else {
                            CopyInt16Fast(evDst + evictCnt, reinterpret_cast<const __ubuf__ int16_t *>(missOut16.GetPhyAddr()), mc);
                            evictCnt += mc;
                        }
                    }
                    Sync<HardEvent::S_V>();
                }
            }
            if (lruOverflow || !ValidateLruMinMax512Vec(minV, maxV, slotF, slot32) ||
                hits != totalHits || evictCnt != hot - totalHits) {
                error = -1;
                Publish(true);
                return;
            }
        }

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
            auto swapDevG = MakeGmTensor<int32_t>(d.pSwapDevice);
            auto swapHostG = MakeGmTensor<int32_t>(d.pSwapHost);
            auto globalTags = MakeGmTensor<int32_t>(d.pTags);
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

            const int32_t tagScatterThreshold = TagScatterThreshold(hot);
            Sync<HardEvent::MTE3_MTE2>();
            auto *evPtr = reinterpret_cast<const __ubuf__ int16_t *>(evictSlots16.GetPhyAddr());
            if (misses <= tagScatterThreshold || hot > hSize) {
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

    __aicore__ inline static int32_t TagScatterThreshold(int32_t hotSlots)
    {
        // Bulk RMW bandwidth scales with hotSlots; keep scatter below ~hotSlots/256 clamped to [16, 128].
        const int32_t thresh = hotSlots / 256;
        return thresh < 16 ? 16 : (thresh > 128 ? 128 : thresh);
    }

    __aicore__ inline LocalTensor<int32_t> KeysT() const
    {
        return MakeUbTensor<int32_t>(kKeysAddr, uint32_t(hashSize));
    }
    __aicore__ inline LocalTensor<int16_t> ValuesT() const
    {
        return MakeUbTensor<int16_t>(valuesAddr, uint32_t(valuesBytes >> 1));
    }
    __aicore__ inline LocalTensor<int32_t> IoT() const
    {
        return MakeUbTensor<int32_t>(ioAddr, uint32_t(2 * kTile));
    }
    __aicore__ inline LocalTensor<int32_t> OrderT() const
    {
        return MakeUbTensor<int32_t>(orderAddr, uint32_t(orderWords));
    }
    __aicore__ inline LocalTensor<int32_t> ExtraT() const
    {
        return MakeUbTensor<int32_t>(extraAddr, uint32_t(extraWords > 0 ? extraWords : 8));
    }
    __aicore__ inline LocalTensor<int32_t> HotBlkT() const
    {
        return MakeUbTensor<int32_t>(hotBlkCacheAddr, uint32_t(kTile));
    }

    __aicore__ inline void ConfigureWorkSlice(int32_t reqOrderWords)
    {
        const int32_t alignedOrd = (reqOrderWords + 7) & ~7;
        orderWords = alignedOrd < workWords ? alignedOrd : workWords;
        extraWords = workWords > orderWords ? (workWords - orderWords) : 0;
        orderAddr = workAddr;
        extraAddr = workAddr + uint32_t(orderWords) * 4U;
    }

    __aicore__ inline void FindGroupBounds(
        int32_t validRows, int32_t targetGroup, bool ioHasAllReqs, int32_t &outFirst, int32_t &outEnd)
    {
        const uint32_t iAddr = ioAddr;
        auto *ioPtr = MakeUbPtr<const int32_t>(iAddr);
        outFirst = -1;
        outEnd = validRows;
        int32_t groups = 0;
        int32_t prev = -1;
        if (ioHasAllReqs) {
            for (int32_t row = 0; row < validRows; ++row) {
                const int32_t req = ioPtr[row];
                if (row == 0 || req != prev) {
                    if (groups == targetGroup) outFirst = row;
                    else if (groups == targetGroup + 1) {
                        outEnd = row;
                        break;
                    }
                    ++groups;
                }
                prev = req;
            }
            return;
        }
        auto reqG = MakeGmTensor<int32_t>(d.pRequests);
        auto io = MakeUbTensor<int32_t>(iAddr, uint32_t(2 * kTile));
        constexpr int32_t kReqChunk = 2 * kTile;
        for (int32_t base = 0; base < validRows; base += kReqChunk) {
            const int32_t cnt = (validRows - base < kReqChunk) ? (validRows - base) : kReqChunk;
            Sync<HardEvent::S_MTE2>();
            DataCopyPad(io, reqG[base], DataCopyExtParams{1, uint32_t(cnt * sizeof(int32_t)), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            for (int32_t i = 0; i < cnt; ++i) {
                const int32_t row = base + i;
                const int32_t req = ioPtr[i];
                if (row == 0 || req != prev) {
                    if (groups == targetGroup) outFirst = row;
                    else if (groups == targetGroup + 1) {
                        outEnd = row;
                        return;
                    }
                    ++groups;
                }
                prev = req;
            }
        }
    }

    __aicore__ inline void ProcessCoopEntry()
    {
        const uint32_t oAddr = orderAddr;
        const uint32_t iAddr = ioAddr;
        auto *ordPtr = MakeUbPtr<const int32_t>(oAddr);
        auto *ioPtr = MakeUbPtr<const int32_t>(iAddr);
        int32_t validRows = rows;
        if (d.pValidRows) {
            validRows = Read<int32_t>(d.pValidRows);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        if (d.coopEnabled != 0) {
            int32_t G = 0;
            bool allInvalid = true;
            const int32_t stateRows = int32_t(d.stateIndexCount);
            const int32_t tagRows = int32_t(d.tagRows);
            bool cachedStates = false;
            if (validRows > 0 && d.pStates && stateRows > 0 && stateRows <= 2 * kTile) {
                auto stG = MakeGmTensor<int32_t>(d.pStates);
                DataCopyPad(MakeUbTensor<int32_t>(oAddr, uint32_t(stateRows)), stG[0],
                            DataCopyExtParams{1, uint32_t(stateRows * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
                cachedStates = true;
            }
            bool hasGroupStarts = false;
            if (validRows > 0) {
                if (!d.pRequests) {
                    G = validRows;
                    for (int32_t r = 0; r < validRows; ++r) {
                        int32_t st = r;
                        if (d.pStates) {
                            st = (r < stateRows) ? (cachedStates ? ordPtr[r] : Read<int32_t>(d.pStates, r)) : -1;
                        }
                        if (st >= 0 && st < tagRows) {
                            allInvalid = false;
                            break;
                        }
                    }
                } else {
                    auto reqG = MakeGmTensor<int32_t>(d.pRequests);
                    auto io = MakeUbTensor<int32_t>(iAddr, uint32_t(2 * kTile));
                    constexpr int32_t kReqChunk = 2 * kTile;
                    // Cache groupStarts[0..G] in order[256..] when orderWords allows (avoids 2nd scan in ProcessCooperative).
                    const bool canCacheGs = (orderWords >= 256 + validRows + 1);
                    auto *gsPtr = MakeUbPtr<int32_t>(oAddr + 256U * 4U);
                    int32_t prev = -1;
                    for (int32_t base = 0; base < validRows; base += kReqChunk) {
                        const int32_t cnt = (validRows - base < kReqChunk) ? (validRows - base) : kReqChunk;
                        if (base > 0) Sync<HardEvent::S_MTE2>();
                        DataCopyPad(io, reqG[base], DataCopyExtParams{1, uint32_t(cnt * sizeof(int32_t)), 0, 0, 0},
                                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                        Sync<HardEvent::MTE2_S>();
                        for (int32_t i = 0; i < cnt; ++i) {
                            const int32_t r = base + i;
                            const int32_t req = ioPtr[i];
                            if (r == 0 || req != prev) {
                                if (canCacheGs) gsPtr[G] = r;
                                ++G;
                                prev = req;
                                if (allInvalid) {
                                    int32_t st = req;
                                    if (d.pStates) {
                                        st = (req >= 0 && req < stateRows)
                                            ? (cachedStates ? ordPtr[req] : Read<int32_t>(d.pStates, req))
                                            : -1;
                                    }
                                    if (st >= 0 && st < tagRows) allInvalid = false;
                                }
                            }
                        }
                    }
                    if (canCacheGs) {
                        gsPtr[G] = validRows;
                        hasGroupStarts = true;
                    }
                }
            }
            const int32_t blockDim = int32_t(d.usedCoreNum);
            const int32_t p1Cols = int32_t(d.sourceColumns);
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
            constexpr int32_t kMinCoopCores = int32_t(kResolverArch22MinCoopCores);
            if (G * kMinCoopCores <= blockDim) {
                // Re-slice unified work[] for cooperative path: order only needs coopOrdW,
                // maximizing extraWords for large hot buffers (e.g. 24K..32K).
                ConfigureWorkSlice(int32_t(resolver_arch22_coop_order_words(uint64_t(d.maxUnionRows))));
                ProcessCooperative(validRows, G, blockDim, p1Cols, hasGroupStarts);
                return;
            }
            // High-concurrency single-core-per-group path (zero SyncAll, zero workspace):
            // Track whether io[0..validRows) still holds req_ids when validRows <= 2 * kTile.
            bool ioReqValid = (validRows <= 2 * kTile);
            // 1. Clear tail graph-padding rows [validRows..rows).
            for (int32_t r = validRows + b; r < rows; r += blockDim) {
                ResetGroupState();
                first = r;
                end = r + 1;
                Publish(false);
                ioReqValid = false;
            }
            // 2. Process assigned request groups g = b, b + blockDim, ...
            const int32_t maxU = int32_t(d.maxUnionRows) < hashSize ? int32_t(d.maxUnionRows) : hashSize;
            const int32_t ordSaveW = ((maxU + 63) & ~63) / 2;
            const int32_t minVecExW = ordSaveW > int32_t(kResolverArch22CoopMinExtraWords)
                ? ordSaveW : int32_t(kResolverArch22CoopMinExtraWords);
            // Keep the wide build when it fits. Otherwise use 512-wide tiles
            // and start extra[] just after the last live order[] region.
            const int32_t compactOrdW = int32_t(resolver_arch22_single_order_words(hot, maxU));
            const int32_t wideOrdW = int32_t(kResolverArch22CoopMinOrderWords);
            const int32_t vecOrdW = compactOrdW < wideOrdW && workWords >= wideOrdW + minVecExW
                ? wideOrdW : compactOrdW;
            const int32_t vecExW = workWords > vecOrdW ? (workWords - vecOrdW) : 0;
            const bool hasVecSingleUb =
                (workWords >= vecOrdW) && (vecExW >= minVecExW) && (hot <= 2 * hashSize);
            for (int32_t g = b; g < G; g += blockDim) {
                int32_t gFirst = g;
                int32_t gEnd = g + 1;
                if (d.pRequests) {
                    FindGroupBounds(validRows, g, ioReqValid, gFirst, gEnd);
                    ioReqValid = (validRows <= 2 * kTile);
                }
                if (gFirst >= 0 && gFirst < gEnd) {
                    ioReqValid = false;
                    ResetGroupState();
                    first = gFirst;
                    end = gEnd;
                    const bool valid = BindRow(first, validRows);
                    if (!valid) {
                        Publish(false);
                    } else if (!PublishResident()) {
                        const bool canVecSingle =
                            hasVecSingleUb &&
                            request >= 0 && request < int32_t(d.sourceRows) &&
                            state >= 0 && state < int32_t(d.residentRows);
                        if (canVecSingle) {
                            ConfigureWorkSlice(vecOrdW);
                            ProcessSingleGroupVec(p1Cols);
                        } else {
                            ConfigureWorkSlice(int32_t(resolver_arch22_order_words(uint64_t(hot))));
                            ProcessSingleGroup();
                        }
                    }
                }
            }
            return;
        }
    }

    __aicore__ inline void ProcessLegacyEntry()
    {
        int32_t validRows = rows;
        if (d.pValidRows) {
            validRows = Read<int32_t>(d.pValidRows);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        const bool grouped = d.pRequests && rows <= 2 * kTile;
        first = GetBlockIdx();
        end = first + 1;
        bool valid = BindRow(first, validRows);
        if (!grouped) {
            if (valid && PublishResident()) return;
            if (first < validRows && first && d.pRequests && Request(first - 1) == request) return;
            while (d.pRequests && end < validRows && Request(end) == request) ++end;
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
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
        auto extra = ExtraT();
        auto io = IoT();
        if (PublishResident(true)) return;
        // One vector Duplicate replaces the scalar clear; the hash must be
        // ready before the first Lookup insert.
        Duplicate(keys, int32_t(-1), hashSize);
        Sync<HardEvent::V_S>();
        // Construct the entire cold union before inspecting or evicting Hot.
        // Descriptor fields are hoisted into locals: the compiler cannot
        // prove the opaque UB tensor ops do not alias the descriptor, so
        // every d.* access would otherwise re-load UB inside the hot loop.
        const uint64_t logicalBase = d.pLogical;
        const int64_t logicalStride = d.logicalStride;
        // The output buffer is not written until Publish, so it carries the cold
        // host id for the later passes. A resident token stores -1 and never
        // enters the union.
        const uint64_t stagingBase = d.pPhysical;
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
        const int32_t wantedColumns = d.sourceColumns < pageBudget ? d.sourceColumns : pageBudget;
        const int32_t windowColumns = (wantedColumns + 7) / 8 * 8 > pageBudget
            ? pageBudget : (wantedColumns + 7) / 8 * 8;
        const int32_t windows = windowColumns > 0 ? (d.sourceColumns + windowColumns - 1) / windowColumns : 0;
        const bool vecUnion = d.pSource && d.pResident && d.sourceColumns > 0 &&
            d.sourceColumns == d.residentColumns &&
            d.sourceBlockSize == 128 && d.residentBlockSize == 128 &&
            windowColumns > 0 && orderWords >= kPageBase + 2 * windowColumns &&
            topk >= 64 && topk % 64 == 0 &&
            request >= 0 && request < d.sourceRows &&
            state >= 0 && state < d.residentRows && d.hostRows <= kResolverFp32ExactLimit &&
            d.sourceColumns <= int64_t(INT32_MAX) / int64_t(kResolverArch22FastBlockSize) &&
            // At 2^24 an adjacent int32 block ID can round to the sentinel.
            d.residentNullBlock < kResidentNullBlockFp32Limit;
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
        const bool handoff = !d.pMissMask && d.pAttention && d.pResolved &&
            d.hotBlockSize == 128 &&
            d.attentionStride >= topk && d.attentionBlockStride <= int64_t(INT32_MAX) &&
            orderWords >= 2 * kTile;
        const int32_t emitBase = permWords;
        const int32_t vecEmitMask = emitBase + 8 * kTile + 64;
        const int32_t vecEmitTagStage = emitBase + 9 * kTile;
        const bool vecEmitGM = handoff && topk >= 64 && topk % 64 == 0 &&
            emitBase + 10 * kTile <= orderWords;
        if (vecUnion && windows == 1) LoadUnionPages(0, windowColumns, int32_t(d.sourceColumns));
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
                    Store(d.pResolved, int64_t(row) * topk + base, hostS, n);
                    Store(d.pAttention, int64_t(row) * int64_t(d.attentionStride) + base, devS, n);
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
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pTags));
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
        globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pLru));
        const int64_t lruRowBase = int64_t(state) * hot;
        int32_t hits = 0, evictable = 0;
        const bool vecLegacyLru = (hot % int32_t(kResolverArch22VecChunk) == 0) &&
                                  (hot <= int32_t(kResolverArch22CoopMaxHotSlots)) &&
                                  (extraWords >= int32_t(kResolverArch22LruVecExtraWords));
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
        if (int64_t(hits) + int64_t(misses) > int64_t(d.maxUnionRows) || hits + misses > hot) error = hits + misses;
        if (error) { Publish(true); return; }

        // The union pass already resolved every cold token, and a slot is
        // assigned on the first reference, so this pass emits the final
        // output/attention directly instead of leaving it to a third pass.
        // The miss mask keeps the old path: it needs the finished hash.
        const bool compact = d.attentionCapacity != 0;
        const uint64_t hostOut = d.pResolved;
        const uint64_t attentionOut = d.pAttention;
        const int64_t attentionStride = d.attentionStride;
        const int32_t blockSpan = d.hotBlockSize;
        const int64_t attentionGap = d.attentionBlockStride;
        const int64_t attentionCapacity = d.attentionCapacity;
        const bool emitFits = emitBase + 4 * kTile <= orderWords;
        const bool emitInline = !d.pMissMask && emitFits;
        auto outTile = order[emitBase];
        auto hostTile = order[emitBase + kTile];
        auto rowOut = order[emitBase + 2 * kTile];
        auto tagStage = order[emitBase + 3 * kTile];
        int32_t tagSlots[kTagBatch];
        int32_t rank = 0, buffered = 0, tagCount = 0;
        const int64_t swapBase = int64_t(first) * topk;
        const bool bulkTagRmw = vecEmitGM && d.pTags && d.pSwapHost &&
                                hot <= hashSize && misses > TagScatterThreshold(hot);
        if (vecEmitGM) {
            EmitHandoff(emitBase, vecEmitMask, vecEmitTagStage, bulkTagRmw);
            if (bulkTagRmw) {
                // High-miss path: keys[0..hashSize) is dead after EmitHandoff
                // (!d.pMissMask guarantees Publish is not called). Patch the
                // entire hot-tag row in UB from swap_host + perm and write back
                // in one contiguous MTE3 transfer instead of thousands of 4B stores.
                GlobalTensor<int32_t> swapHostG;
                swapHostG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pSwapHost));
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
                Store(d.pTags, tagRowBase, keys, uint32_t(hot));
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
                                        Store(d.pSwapHost, swapBase + rank - buffered, io, buffered);
                                        Store(d.pSwapDevice, swapBase + rank - buffered, io[kTile], buffered);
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
                    Store(d.pPhysical, int64_t(row) * topk + base, outTile, extent);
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
                Store(d.pCounts, int64_t(row) * d.countsStride, rowOut, 1);
                int32_t swaps = misses - (row - first) * topk;
                swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
                rowOut.SetValue(0, swaps);
                Store(d.pSwapCounts, row, rowOut, 1);
                for (int32_t i = 0; i < 8; ++i) rowOut.SetValue(i, 0);
                if (row == first) {
                    rowOut.SetValue(0, error);
                    rowOut.SetValue(1, error ? 0 : references - misses);
                    rowOut.SetValue(2, error ? 0 : misses);
                }
                Store(d.pErrors, int64_t(row) * 8, rowOut, 8);
            }
            FlushTags(globalTags, tagStage, tagSlots, tagCount);
            hotBlkCached = false;
        }
        int32_t remaining = hot - hits - misses;
        // Write back globalLru using 2 x 4 KiB Ping-Pong buffers above perm[]
        // (order[permWords .. permWords + 2048), always <= 10 * kTile).
        constexpr int32_t kLruOutChunk = 2048;
        constexpr int32_t kLruOutChunkWords = kLruOutChunk / int32_t(sizeof(int32_t) / sizeof(int16_t));
        static_assert(2 * kLruOutChunkWords <= int32_t(kResolverArch22OrderScratchWords),
                      "Legacy LRU ping-pong buffers exceed order scratch above perm[]");
        LocalTensor<int16_t> lruOutBufs[2] = {
            order[permWords].ReinterpretCast<int16_t>(),
            order[permWords + kLruOutChunkWords].ReinterpretCast<int16_t>(),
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
            if (d.pLru) {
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
        auto keys = KeysT();
        auto values = ValuesT();
        auto order = OrderT();
        auto io = IoT();
        // Recompute translations; never read another program's output or
        // scalar-cache data that has just been updated by MTE3. Descriptor
        // fields are hoisted into locals: the compiler cannot prove the
        // opaque UB tensor ops do not alias the descriptor, so every d.*
        // access would otherwise re-load UB inside the hot loop.
        const bool compact = d.attentionCapacity != 0;
        const uint64_t logicalBase = d.pLogical;
        const int64_t logicalStride = d.logicalStride;
        const uint64_t deviceOut = d.pPhysical;
        const uint64_t stagingBase = d.pPhysical;
        const uint64_t hostOut = d.pResolved;
        const uint64_t attentionOut = d.pAttention;
        const int64_t attentionStride = d.attentionStride;
        const int32_t blockSpan = d.hotBlockSize;
        const int64_t attentionGap = d.attentionBlockStride;
        const int64_t attentionCapacity = d.attentionCapacity;
        const uint64_t maskOut = d.pMissMask;
        const bool byteMask = d.byteMissMask != 0;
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
            if (d.pCounts) vcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pCounts));
            if (d.pSwapCounts) scG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pSwapCounts));
            if (d.pErrors) errG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pErrors));
            GlobalTensor<uint8_t> maskB;
            GlobalTensor<int32_t> maskW;
            if (maskOut) {
                if (byteMask) maskB.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(maskOut));
                else maskW.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(maskOut));
            }
            const int64_t vcStride = d.countsStride;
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
                if (d.pCounts) {
                    DataCopyPad(vcG[int64_t(row) * vcStride], zeroBuf, DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
                }
                if (d.pSwapCounts) {
                    DataCopyPad(scG[row], zeroBuf, DataCopyExtParams{1, uint32_t(sizeof(int32_t)), 0, 0, 0});
                }
                if (d.pErrors) {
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
            Scalar(d.pCounts, int64_t(row) * d.countsStride, count);
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            Scalar(d.pSwapCounts, row, error ? 0 : swaps);
            for (int32_t i = 0; i < 8; ++i) io.SetValue(i, 0);
            if (row == first) {
                io.SetValue(0, error);
                io.SetValue(1, error ? 0 : references - misses);
                io.SetValue(2, error ? 0 : misses);
            }
            Store(d.pErrors, int64_t(row) * 8, io, 8);
        }
    }

private:
    HiSparseArch22Params d;
    int32_t rows, topk, hot, hashSize, permWords, workWords = 0, orderWords = 0, valuesBytes, extraWords = 0;
    int32_t first = 0, end = 0, request = -1, state = -1;
    int32_t references = 0, uniqueCold = 0, misses = 0, error = 0;
    bool hotBlkCached = false;
    bool useVecHash = false;
    bool isPow2Hash = false;
    uint32_t hashMask = 0;
    uint32_t hashKeepShift = 0;
    // Last valid page/block-table entries cached by Translate/Physical.
    int32_t reqCol = -1, reqPage = 0, stCol = -1, stPage = 0, blkCol = -1, blkPage = 0;
    static constexpr uint32_t kKeysAddr = 0U;
    uint32_t valuesAddr = 0, ioAddr = 0, workAddr = 0, orderAddr = 0, extraAddr = 0, hotBlkCacheAddr = 0;
};

}  // namespace
