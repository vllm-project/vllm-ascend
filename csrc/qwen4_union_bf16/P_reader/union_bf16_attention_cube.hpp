// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/atlasa2/copy_l1_to_l0a.hpp"
#include "catlass/gemm/tile/atlasa2/copy_l1_to_l0b.hpp"
#include "catlass/gemm/tile/atlasa2/copy_l0c_to_gm.hpp"
#include "catlass/layout/layout.hpp"

namespace UnionA3NoPackWideBase {
using namespace AscendC;
using BF16 = bfloat16_t;
using Arch = Catlass::Arch::AtlasA2;
#ifndef DS_PREFETCH
#define DS_PREFETCH 0
#endif
#ifndef DS_FINE_PHASE
#define DS_FINE_PHASE 0
#endif
constexpr uint32_t S = 128;
constexpr uint32_t M = 16, N = 128, D = 256, Rows = 8, MaskTokens = 8256;

// Fine mode drains only the three owners of L0 resources. Initial zero and
// task-final full barriers remain. It is a CPU-compiled experiment, not proven.
__aicore__ inline void phase_end() {
    if constexpr (DS_FINE_PHASE) {
        PipeBarrier<PIPE_MTE1>();
        PipeBarrier<PIPE_M>();
        PipeBarrier<PIPE_FIX>();
    } else {
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline uint32_t unionKeyBits(uint32_t mask) {
    return (mask | (mask >> 4) | (mask >> 8) | (mask >> 12)) & 15;
}

__aicore__ inline void cube(
    GM_ADDR query, GM_ADDR cache, GM_ADDR groupInput, GM_ADDR maskInput, GM_ADDR countInput,
    GM_ADDR scoreOutput, GM_ADDR probabilityInput, GM_ADDR contributionOutput, uint64_t pageStride,
    uint64_t queryRowStride, uint64_t queryHeadStride, uint32_t batch, uint32_t kvHead,
    uint32_t gqa, uint32_t headTile, uint32_t numRows) {
    TPipe pipe;
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> l0a;
    TBuf<TPosition::B2> l0b;
    TBuf<TPosition::CO1> l0c;
    pipe.InitBuffer(l1, (M * D + 3 * 2 * N * D + M * N) * sizeof(BF16));
    pipe.InitBuffer(l0a, (M * D + M * N) * sizeof(BF16));
    pipe.InitBuffer(l0b, N * D * sizeof(BF16));
    pipe.InitBuffer(l0c, M * D * sizeof(float));
    // 2201 TPipe owns preseeded M_MTE1 IDs0/1/2. This token is private,
    // initially clear, and released only after every Set has been consumed.
    const auto mToMte1 = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
    auto qL1 = l1.Get<BF16>();
    auto kvSlots = qL1[M * D];
    auto pL1 = kvSlots[3 * 2 * N * D];
    auto qL0 = l0a.Get<BF16>();
    auto pL0 = qL0[M * D];
    auto kL0 = l0b.Get<BF16>();
    auto vL0 = kL0[N * S];  // K[0,32768), V[32768,65536): no alias
    auto accumulator = l0c.Get<float>();
    GlobalTensor<BF16> gQuery, gCache, gProbability;
    GlobalTensor<int32_t> counts;
    GlobalTensor<uint64_t> descriptors;
    GlobalTensor<float> gScores, gContribution;
    gQuery.SetGlobalBuffer(reinterpret_cast<__gm__ BF16*>(query));
    gCache.SetGlobalBuffer(reinterpret_cast<__gm__ BF16*>(cache));
    gProbability.SetGlobalBuffer(reinterpret_cast<__gm__ BF16*>(probabilityInput));
    descriptors.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(groupInput));
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countInput));
    gScores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoreOutput));
    gContribution.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(contributionOutput));
    const uint32_t count = counts.GetValue(0);
    const uint32_t tiles = (count + 31) / 32;
    // Preserve exact zero padding for missing query rows/heads, including NaN tails.
    InitConstValueParams<BF16> qZero;
    qZero.repeatTimes = 16; qZero.blockNum = M; qZero.dstGap = 0; qZero.initValue = BF16(0.0F);
    InitConstValue(qL1, qZero);
    PipeBarrier<PIPE_ALL>();  // complete L1 zero before overlapping ND2NZ/head DMA
    const uint32_t remainingRows = numRows - batch * 4;
    const uint32_t validRows = remainingRows < 4 ? remainingRows : 4;
    const uint32_t remainingHeads = gqa - headTile * 4;
    const uint32_t validHeads = remainingHeads < 4 ? remainingHeads : 4;
    if (queryRowStride == 4 * D && queryHeadStride == D && gqa == 4 && kvHead == 0 && headTile == 0) {
        Nd2NzParams copy;
        copy.ndNum = 1; copy.nValue = validRows * 4; copy.dValue = D;
        copy.srcNdMatrixStride = 0; copy.srcDValue = D;
        copy.dstNzC0Stride = M; copy.dstNzNStride = 1; copy.dstNzMatrixStride = M * D;
        DataCopy(qL1, gQuery[uint64_t(batch) * 4 * queryRowStride], copy);
    } else {
        const uint32_t firstHead = kvHead * gqa + headTile * 4;
        for (uint32_t row = 0; row < validRows; ++row) {
            for (uint32_t head = 0; head < validHeads; ++head) {
                const uint64_t source = uint64_t(batch * 4 + row) * queryRowStride +
                    uint64_t(firstHead + head) * queryHeadStride;
                DataCopy(qL1[(row * 4 + head) * 16], gQuery[source],
                    DataCopyParams(16, 1, 0, M - 1));
            }
        }
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    using AIn = Catlass::Gemm::GemmType<BF16, Catlass::layout::zN, TPosition::A1>;
    using AOut = Catlass::Gemm::GemmType<BF16, Catlass::layout::zZ, TPosition::A2>;
    using KIn = Catlass::Gemm::GemmType<BF16, Catlass::layout::nZ, TPosition::B1>;
    using KOut = Catlass::Gemm::GemmType<BF16, Catlass::layout::nZ, TPosition::B2>;
    Catlass::Gemm::Tile::CopyL1ToL0A<Arch, AIn, AOut> copyA;
    Catlass::Gemm::Tile::CopyL1ToL0B<Arch, KIn, KOut> copyK;
    Catlass::Gemm::Tile::CopyL1ToL0B<Arch, AIn> copyV;
    Catlass::Gemm::Tile::CopyL0CToGm<Arch, float,
        Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>> store;
    copyA(qL0, qL1, Catlass::layout::zZ::MakeLayout<BF16>(M, D), Catlass::layout::zN::MakeLayout<BF16>(M, D));
    // Fill three score slots, then interleave a future QK with each PV.
    // Vector processes tiles in order with independent GM and L1 slot storage.
    for (uint32_t step = 0; step < tiles + 2; ++step) {
        if (step < tiles) {
            const uint32_t tile = step;
            const uint32_t slot = tile % 3;
            auto kvL1 = kvSlots[slot * 2 * N * D];
        // Same N128 DMA operations, supplied by an exact private piece builder.
        uint64_t descriptor = descriptors.GetValue(tile * 32);
        if ((descriptor >> 48) & 1U) {
            InitConstValueParams<BF16> zero;
            zero.repeatTimes = 32; zero.blockNum = N; zero.dstGap = 0;
            zero.initValue = BF16(0.0F);
            InitConstValue(kvL1, zero);
            PipeBarrier<PIPE_ALL>(); // unchanged masked/tail L1-zero boundary
        }
        for (uint32_t piece = 0; piece < 32; ++piece) {
            const uint32_t first = uint32_t(descriptor);
            const uint32_t run = uint32_t((descriptor >> 32) & 63U);
            const uint32_t destinationGroup = uint32_t((descriptor >> 38) & 31U);
            const uint32_t bits = uint32_t((descriptor >> 43) & 15U);
            const uint64_t source = uint64_t(first / 32) * pageStride + first % 32 * 4 * 16;
            const uint32_t target = destinationGroup * 4 * 16;
            if (bits == 15) {
                const uint32_t blocks = run * 4;
                DataCopy(kvL1[target], gCache[source], DataCopyParams(32, blocks, 128 - blocks, N - blocks));
            } else {
                for (uint32_t token = 0; token < 4; ++token)
                    if (bits & (1U << token))
                        DataCopy(kvL1[target + token * 16], gCache[source + token * 16], DataCopyParams(32, 1, 127, N - 1));
            }
            if ((descriptor >> 47) & 1U) break;
            if (piece + 1 < 32) descriptor = descriptors.GetValue(tile * 32 + piece + 1);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        // Split reduction dimension. Accumulate both QK slices in FP32 L0C,
        // then publish one complete score tile; no partial-score GM round trip.
        for (uint32_t d = 0; d < D; d += S) {
            copyK(kL0, kvL1[d * N], Catlass::layout::nZ::MakeLayout<BF16>(S, N),
                  Catlass::layout::nZ::MakeLayout<BF16>(D, N));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams qk;
            qk.m = M; qk.n = N; qk.k = S; qk.cmatrixInitVal = d == 0;
            Mmad(accumulator, qL0[d * M], kL0, qk);
            if constexpr (DS_PREFETCH) {
                if (d + S == D && step >= 2) {
                    // This V belongs to tile(step-2), resident in another L1 slot.
                    // M reads only the K bank while MTE1 writes only the V bank.
                    // Completion is joined by phase_end before PV; no deferred token.
                    auto oldKv = kvSlots[((step - 2) % 3) * 2 * N * D];
                    copyV(vL0, oldKv[N * D], Catlass::layout::nZ::MakeLayout<BF16>(N, S),
                          Catlass::layout::zN::MakeLayout<BF16>(N, D));
                }
            }
            SetFlag<HardEvent::M_MTE1>(mToMte1);
            WaitFlag<HardEvent::M_MTE1>(mToMte1);
            // Explicit same-bank load completion / reduction-phase completion.
            PipeBarrier<PIPE_MTE1>();
            PipeBarrier<PIPE_M>();
        }
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        store(gScores[slot * M * N], accumulator, Catlass::layout::RowMajor(M, N),
            Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord(M, N)));
        CrossCoreSetFlag<2, PIPE_FIX>(slot * 3);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        phase_end();  // all-fence control or explicit MTE1/M/FIX drain
        }
        if (step >= 2) {
            const uint32_t tile = step - 2;
            const uint32_t slot = tile % 3;
            auto kvL1 = kvSlots[slot * 2 * N * D];
        CrossCoreWaitFlag(slot * 3 + 1);            // both probability halves ready
        Nd2NzParams pCopy;
        pCopy.ndNum = 1;
        pCopy.nValue = M;
        pCopy.dValue = N;
        pCopy.srcNdMatrixStride = 0;
        pCopy.srcDValue = N;
        pCopy.dstNzC0Stride = M;
        pCopy.dstNzNStride = 1;
        pCopy.dstNzMatrixStride = M * N;
        DataCopy(pL1, gProbability[slot * M * N], pCopy);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        copyA(pL0, pL1, Catlass::layout::zZ::MakeLayout<BF16>(M, N), Catlass::layout::zN::MakeLayout<BF16>(M, N));
        for (uint32_t d = 0; d < D; d += S) {
            const bool preloaded = DS_PREFETCH && step < tiles && d == 0;
            if (!preloaded) {
                copyV(vL0, kvL1[N * D + d * N],
                      Catlass::layout::nZ::MakeLayout<BF16>(N, S),
                      Catlass::layout::zN::MakeLayout<BF16>(N, D));
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams pv;
            pv.m = M; pv.n = S; pv.k = N; pv.cmatrixInitVal = true;
            Mmad(accumulator, pL0, vL0, pv);
            SetFlag<HardEvent::M_MTE1>(mToMte1);
            WaitFlag<HardEvent::M_MTE1>(mToMte1);
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            // Each slice stores Mx128 with full row stride256, preserving the
            // original contribution ABI consumed by the unchanged Vector side.
            store(gContribution[slot * M * D + d], accumulator,
                  Catlass::layout::RowMajor(M, S, D),
                  Catlass::layout::zN::MakeLayoutInL0C(Catlass::MakeCoord(M, S)));
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            phase_end(); // includes V-bank reuse before the next output slice
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot * 3 + 2);

        }
    }
    CrossCoreWaitFlag(9);  // both final output halves committed
    PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<HardEvent::M_MTE1>(mToMte1);
}

}  // namespace UnionA3NoPackWideBase
