// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Pure-AIV Per-Request DirectKeyPoolCompressAndWrite for Ascend 910C.
// - Grid-strided AIV blocks across arbitrary numReqs (1 req/block up to device AIV count),
//   ZERO cross-core SyncAll, ZERO GM state buffer, < 20 KB UB.
// - Consumes separate N=128 BF16 projections kBf16 [T, 128] and gBf16 [T, 128] (bit-exact with baseline).
// - Exact CANN 9.2.1 A3 arithmetic contract:
//     1. BF16 -> FP32 promotion for K and G;
//     2. FP32 population-variance LayerNorm on K (var + normEps, gamma/beta in FP32);
//     3. Snapshot <= (startOffset % 4) history rows from tail_cache into UB BEFORE any tail writes;
//     4. For each completed 4-token pool: softmax_fp32(G + APE) -> round p to BF16 -> promote p to FP32
//        -> pairwise sum ((z0 + z2) + (z1 + z3)) -> round to BF16 -> direct store to indexer_cache;
//     5. Direct store FP32 (K_normed, G_raw) to tail_cache for BOTH speculative (C=7) and non-spec (C=4).

#include "kernel_operator.h"

using namespace AscendC;

namespace {

// Genuine algorithmic/UB constraints: 4-token pool ring and 128-dim GLM-Next indexer heads.
constexpr int32_t kHeadDim = 128;
constexpr int32_t kTailRowFloats = 256;
constexpr int32_t kPoolSize = 4;

class DirectKeyPoolKernel {
public:
    __aicore__ inline DirectKeyPoolKernel() {}

    __aicore__ inline void Init(
        GM_ADDR kBf16,
        GM_ADDR gBf16,
        GM_ADDR normW,
        GM_ADDR normB,
        GM_ADDR ape,
        GM_ADDR tailCache,
        GM_ADDR indexerCache,
        GM_ADDR queryStartLoc,
        GM_ADDR startOffsets,
        GM_ADDR historyIndices,
        GM_ADDR writeIndices,
        GM_ADDR slotMapping,
        int32_t numReqs,
        int32_t numTokens,
        int64_t tailBlocks,
        int32_t tailCap,
        int32_t pageRows,
        int64_t tailPageStrideFloats,
        int64_t cacheBlocks,
        int32_t cacheBlockSize,
        int64_t cachePageStrideElems,
        int64_t writeStride,
        int32_t writeWidth,
        int32_t hasNorm,
        int32_t speculative,
        float normEps)
    {
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        blockNum_ = static_cast<int64_t>(GetBlockNum());
        numReqs_ = static_cast<int64_t>(numReqs);
        numTokens_ = static_cast<int64_t>(numTokens);
        tailBlocks_ = tailBlocks;
        tailCap_ = tailCap;
        pageRows_ = pageRows;
        tailPageStrideFloats_ = tailPageStrideFloats;
        cacheBlocks_ = cacheBlocks;
        cacheBlockSize_ = cacheBlockSize;
        cachePageStrideElems_ = cachePageStrideElems;
        writeStride_ = writeStride;
        writeWidth_ = writeWidth;
        hasNorm_ = hasNorm;
        speculative_ = speculative;
        normEps_ = normEps;

        kGmAddr_ = kBf16;
        gGmAddr_ = gBf16;
        tailGmAddr_ = tailCache;
        cacheGmAddr_ = indexerCache;

        normWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normW));
        normBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normB));
        apeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ape));
        qslGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(queryStartLoc));
        startOffGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(startOffsets));
        histIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(historyIndices));
        writeIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(writeIndices));
        slotMapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slotMapping));

        // Total UB < 20 KB: zero spill, all buffers 32B-aligned
        pipe_.InitBuffer(normWBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(normBBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(apeBuf_, kPoolSize * kHeadDim * sizeof(float));
        pipe_.InitBuffer(ringKBuf_, kPoolSize * kHeadDim * sizeof(float));
        pipe_.InitBuffer(ringGBuf_, kPoolSize * kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpBf16Buf_, kPoolSize * kHeadDim * sizeof(bfloat16_t));
        pipe_.InitBuffer(tmpTailBuf_, kTailRowFloats * sizeof(float));
        pipe_.InitBuffer(tmpK0Buf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpG0Buf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpA0Buf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpA1Buf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpA2Buf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpA3Buf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpMaxBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(tmpSumBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(redWorkBuf_, kHeadDim * sizeof(float));
        pipe_.InitBuffer(redOutBuf_, 32);
    }

    __aicore__ inline void StoreTailRow(int64_t dest, const LocalTensor<float>& kVec, const LocalTensor<float>& gVec)
    {
        if (dest < 0) {
            return;
        }
        const int64_t page = dest / static_cast<int64_t>(pageRows_);
        const int64_t rowInPage = dest % static_cast<int64_t>(pageRows_);
        if (page >= tailBlocks_ || rowInPage >= static_cast<int64_t>(tailCap_)) {
            return;
        }
        LocalTensor<float> tailRow = tmpTailBuf_.Get<float>();
        DataCopy(tailRow[0], kVec, kHeadDim);
        DataCopy(tailRow[kHeadDim], gVec, kHeadDim);
        PipeBarrier<PIPE_ALL>();
        const int64_t gmOff = page * tailPageStrideFloats_ + rowInPage * kTailRowFloats;
        GlobalTensor<float> gTailDst;
        gTailDst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tailGmAddr_) + gmOff);
        DataCopy(gTailDst, tailRow, kTailRowFloats);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadHistoryRow(int32_t slotIdx, int64_t hIdx)
    {
        LocalTensor<float> ringK = ringKBuf_.Get<float>();
        LocalTensor<float> ringG = ringGBuf_.Get<float>();
        LocalTensor<float> dstK = ringK[slotIdx * kHeadDim];
        LocalTensor<float> dstG = ringG[slotIdx * kHeadDim];
        if (hIdx < 0) {
            Duplicate(dstK, 0.0f, kHeadDim);
            Duplicate(dstG, 0.0f, kHeadDim);
            PipeBarrier<PIPE_V>();
            return;
        }
        const int64_t page = hIdx / static_cast<int64_t>(pageRows_);
        const int64_t rowInPage = hIdx % static_cast<int64_t>(pageRows_);
        if (page >= tailBlocks_ || rowInPage >= static_cast<int64_t>(tailCap_)) {
            Duplicate(dstK, 0.0f, kHeadDim);
            Duplicate(dstG, 0.0f, kHeadDim);
            PipeBarrier<PIPE_V>();
            return;
        }
        LocalTensor<float> tailRow = tmpTailBuf_.Get<float>();
        const int64_t gmOff = page * tailPageStrideFloats_ + rowInPage * kTailRowFloats;
        GlobalTensor<float> gTailSrc;
        gTailSrc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tailGmAddr_) + gmOff);
        DataCopy(tailRow, gTailSrc, kTailRowFloats);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dstK, tailRow[0], kHeadDim);
        DataCopy(dstG, tailRow[kHeadDim], kHeadDim);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> ape = apeBuf_.Get<float>();
        DataCopy(ape, apeGm_, kPoolSize * kHeadDim);
        LocalTensor<float> normW = normWBuf_.Get<float>();
        LocalTensor<float> normB = normBBuf_.Get<float>();
        if (hasNorm_ != 0) {
            DataCopy(normW, normWGm_, kHeadDim);
            DataCopy(normB, normBGm_, kHeadDim);
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> ringK = ringKBuf_.Get<float>();
        LocalTensor<float> ringG = ringGBuf_.Get<float>();
        LocalTensor<bfloat16_t> tmpBf16 = tmpBf16Buf_.Get<bfloat16_t>();
        LocalTensor<float> kF32 = tmpK0Buf_.Get<float>();
        LocalTensor<float> gF32 = tmpG0Buf_.Get<float>();
        LocalTensor<float> a0 = tmpA0Buf_.Get<float>();
        LocalTensor<float> a1 = tmpA1Buf_.Get<float>();
        LocalTensor<float> a2 = tmpA2Buf_.Get<float>();
        LocalTensor<float> a3 = tmpA3Buf_.Get<float>();
        LocalTensor<float> mBuf = tmpMaxBuf_.Get<float>();
        LocalTensor<float> sBuf = tmpSumBuf_.Get<float>();
        LocalTensor<float> redWork = redWorkBuf_.Get<float>();
        LocalTensor<float> redOut = redOutBuf_.Get<float>();
        const int64_t maxCacheSlots = cacheBlocks_ * static_cast<int64_t>(cacheBlockSize_);
        const int64_t writeWidth64 = static_cast<int64_t>(writeWidth_);

        for (int64_t reqIdx = blockIdx_; reqIdx < numReqs_; reqIdx += blockNum_) {
            int64_t q0 = static_cast<int64_t>(qslGm_.GetValue(reqIdx));
            int64_t q1 = static_cast<int64_t>(qslGm_.GetValue(reqIdx + 1));
            if (q0 < 0) {
                q0 = 0;
            } else if (q0 > numTokens_) {
                q0 = numTokens_;
            }
            if (q1 < 0) {
                q1 = 0;
            } else if (q1 > numTokens_) {
                q1 = numTokens_;
            }
            if (q1 <= q0) {
                continue;
            }
            const int64_t length = q1 - q0;
            const int64_t sOff = static_cast<int64_t>(startOffGm_.GetValue(reqIdx));
            if (sOff < 0 || sOff >= kPoolSize) {
                continue;
            }

            // Snapshot <= 3 history rows from tail_cache BEFORE any write to tail_cache!
            for (int32_t h = 0; h < static_cast<int32_t>(sOff); ++h) {
                const int64_t hIdx = histIdxGm_.GetValue(reqIdx * kPoolSize + h);
                LoadHistoryRow(h, hIdx);
            }

            const int64_t retStart = q1 - writeWidth64;

            for (int64_t step = 0; step < length; ++step) {
                const int64_t tok = q0 + step;
                const int64_t tokOff = tok * kHeadDim;

                // Load raw K and raw G together (bf16 -> fp32)
                GlobalTensor<bfloat16_t> gKSrc, gGSrc;
                gKSrc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kGmAddr_) + tokOff);
                gGSrc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gGmAddr_) + tokOff);
                DataCopy(tmpBf16[0], gKSrc, kHeadDim);
                DataCopy(tmpBf16[kHeadDim], gGSrc, kHeadDim);
                PipeBarrier<PIPE_ALL>();
                Cast(kF32, tmpBf16[0], RoundMode::CAST_NONE, kHeadDim);
                Cast(gF32, tmpBf16[kHeadDim], RoundMode::CAST_NONE, kHeadDim);
                PipeBarrier<PIPE_V>();

                // FP32 population-variance LayerNorm on K (128 dims)
                if (hasNorm_ != 0) {
                    ReduceSum<float>(redOut, kF32, redWork, kHeadDim);
                    PipeBarrier<PIPE_ALL>();
                    const float mean = redOut.GetValue(0) * (1.0f / static_cast<float>(kHeadDim));
                    Adds(a0, kF32, -mean, kHeadDim);
                    PipeBarrier<PIPE_V>();
                    Mul(a1, a0, a0, kHeadDim);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(redOut, a1, redWork, kHeadDim);
                    PipeBarrier<PIPE_ALL>();
                    const float var = redOut.GetValue(0) * (1.0f / static_cast<float>(kHeadDim));
                    // Use vector Sqrt on 8 floats (1 block) + FP32 scalar 1.0f / std for exact IEEE-754 rsqrt
                    Duplicate(redOut, var + normEps_, 8);
                    PipeBarrier<PIPE_V>();
                    Sqrt(redOut, redOut, 8);
                    PipeBarrier<PIPE_ALL>();
                    const float invStd = 1.0f / redOut.GetValue(0);
                    Muls(kF32, a0, invStd, kHeadDim);
                    PipeBarrier<PIPE_V>();
                    Mul(kF32, kF32, normW, kHeadDim);
                    PipeBarrier<PIPE_V>();
                    Add(kF32, kF32, normB, kHeadDim);
                    PipeBarrier<PIPE_V>();
                }

                const int32_t posInPool = static_cast<int32_t>((sOff + step) & 3);
                DataCopy(ringK[posInPool * kHeadDim], kF32, kHeadDim);
                DataCopy(ringG[posInPool * kHeadDim], gF32, kHeadDim);
                PipeBarrier<PIPE_V>();

                // Speculative mode: immediately write retained tokens into tail_cache
                if (speculative_ != 0) {
                    const int64_t wCol = tok - retStart;
                    if (wCol >= 0 && wCol < writeWidth64) {
                        const int64_t dest = writeIdxGm_.GetValue(reqIdx * writeStride_ + wCol);
                        StoreTailRow(dest, kF32, gF32);
                    }
                }

                // Completed 4-token pool -> exact CANN 9.2.1 A3 pooled compression -> indexer_cache
                if (posInPool == 3) {
                    const int64_t slot = slotMapGm_.GetValue(tok);
                    if (slot >= 0 && slot < maxCacheSlots) {
                        Add(a0, ringG[0 * kHeadDim], ape[0 * kHeadDim], kHeadDim);
                        Add(a1, ringG[1 * kHeadDim], ape[1 * kHeadDim], kHeadDim);
                        Add(a2, ringG[2 * kHeadDim], ape[2 * kHeadDim], kHeadDim);
                        Add(a3, ringG[3 * kHeadDim], ape[3 * kHeadDim], kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Max(mBuf, a0, a2, kHeadDim);
                        Max(sBuf, a1, a3, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Max(mBuf, mBuf, sBuf, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Sub(a0, a0, mBuf, kHeadDim);
                        Sub(a1, a1, mBuf, kHeadDim);
                        Sub(a2, a2, mBuf, kHeadDim);
                        Sub(a3, a3, mBuf, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Exp(a0, a0, kHeadDim);
                        Exp(a1, a1, kHeadDim);
                        Exp(a2, a2, kHeadDim);
                        Exp(a3, a3, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Add(mBuf, a0, a2, kHeadDim);
                        Add(sBuf, a1, a3, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Add(sBuf, mBuf, sBuf, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        // Softmax prob p_i = e_i / sum -> round to BF16 -> promote back to FP32 -> * K_i
                        Div(a0, a0, sBuf, kHeadDim);
                        Div(a1, a1, sBuf, kHeadDim);
                        Div(a2, a2, sBuf, kHeadDim);
                        Div(a3, a3, sBuf, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Cast(tmpBf16[0 * kHeadDim], a0, RoundMode::CAST_RINT, kHeadDim);
                        Cast(tmpBf16[1 * kHeadDim], a1, RoundMode::CAST_RINT, kHeadDim);
                        Cast(tmpBf16[2 * kHeadDim], a2, RoundMode::CAST_RINT, kHeadDim);
                        Cast(tmpBf16[3 * kHeadDim], a3, RoundMode::CAST_RINT, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Cast(a0, tmpBf16[0 * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
                        Cast(a1, tmpBf16[1 * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
                        Cast(a2, tmpBf16[2 * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
                        Cast(a3, tmpBf16[3 * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Mul(a0, a0, ringK[0 * kHeadDim], kHeadDim);
                        Mul(a1, a1, ringK[1 * kHeadDim], kHeadDim);
                        Mul(a2, a2, ringK[2 * kHeadDim], kHeadDim);
                        Mul(a3, a3, ringK[3 * kHeadDim], kHeadDim);
                        PipeBarrier<PIPE_V>();

                        // Exact CANN A3 pairwise accumulation order: (z0 + z2) + (z1 + z3) -> BF16
                        Add(mBuf, a0, a2, kHeadDim);
                        Add(sBuf, a1, a3, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Add(sBuf, mBuf, sBuf, kHeadDim);
                        PipeBarrier<PIPE_V>();

                        Cast(tmpBf16, sBuf, RoundMode::CAST_RINT, kHeadDim);
                        PipeBarrier<PIPE_ALL>();

                        const int64_t blk = slot / static_cast<int64_t>(cacheBlockSize_);
                        const int64_t offInBlk = slot % static_cast<int64_t>(cacheBlockSize_);
                        const int64_t cacheOff = blk * cachePageStrideElems_ + offInBlk * kHeadDim;
                        GlobalTensor<bfloat16_t> gCacheDst;
                        gCacheDst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cacheGmAddr_) + cacheOff);
                        DataCopy(gCacheDst, tmpBf16, kHeadDim);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
            }

            // Non-speculative mode (e.g. C=4, MTP=0): write final trailing (sOff + length) % 4 ring slots
            if (speculative_ == 0) {
                const int32_t finalTailLen = static_cast<int32_t>((sOff + length) & 3);
                const int32_t count = finalTailLen < writeWidth_ ? finalTailLen : writeWidth_;
                for (int32_t p = 0; p < count; ++p) {
                    const int64_t dest = writeIdxGm_.GetValue(reqIdx * writeStride_ + p);
                    StoreTailRow(dest, ringK[p * kHeadDim], ringG[p * kHeadDim]);
                }
            }

            if (reqIdx + blockNum_ < numReqs_) {
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> normWBuf_, normBBuf_, apeBuf_, ringKBuf_, ringGBuf_;
    TBuf<TPosition::VECCALC> tmpBf16Buf_, tmpTailBuf_, tmpK0Buf_, tmpG0Buf_;
    TBuf<TPosition::VECCALC> tmpA0Buf_, tmpA1Buf_, tmpA2Buf_, tmpA3Buf_;
    TBuf<TPosition::VECCALC> tmpMaxBuf_, tmpSumBuf_, redWorkBuf_, redOutBuf_;

    GM_ADDR kGmAddr_{nullptr};
    GM_ADDR gGmAddr_{nullptr};
    GM_ADDR tailGmAddr_{nullptr};
    GM_ADDR cacheGmAddr_{nullptr};
    GlobalTensor<float> normWGm_, normBGm_, apeGm_;
    GlobalTensor<int32_t> qslGm_, startOffGm_;
    GlobalTensor<int64_t> histIdxGm_, writeIdxGm_, slotMapGm_;

    int64_t blockIdx_{0};
    int64_t blockNum_{1};
    int64_t numReqs_{0};
    int64_t numTokens_{0};
    int64_t tailBlocks_{0};
    int32_t tailCap_{0};
    int32_t pageRows_{0};
    int64_t tailPageStrideFloats_{0};
    int64_t cacheBlocks_{0};
    int32_t cacheBlockSize_{0};
    int64_t cachePageStrideElems_{0};
    int64_t writeStride_{0};
    int32_t writeWidth_{0};
    int32_t hasNorm_{0};
    int32_t speculative_{0};
    float normEps_{1e-6f};
};

}  // namespace

extern "C" __global__ __aicore__ void direct_keypool_compress_and_write_kernel(
    GM_ADDR kBf16,
    GM_ADDR gBf16,
    GM_ADDR normW,
    GM_ADDR normB,
    GM_ADDR ape,
    GM_ADDR tailCache,
    GM_ADDR indexerCache,
    GM_ADDR queryStartLoc,
    GM_ADDR startOffsets,
    GM_ADDR historyIndices,
    GM_ADDR writeIndices,
    GM_ADDR slotMapping,
    int32_t numReqs,
    int32_t numTokens,
    int64_t tailBlocks,
    int32_t tailCap,
    int32_t pageRows,
    int64_t tailPageStrideFloats,
    int64_t cacheBlocks,
    int32_t cacheBlockSize,
    int64_t cachePageStrideElems,
    int64_t writeStride,
    int32_t writeWidth,
    int32_t hasNorm,
    int32_t speculative,
    float normEps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    DirectKeyPoolKernel op;
    op.Init(
        kBf16, gBf16, normW, normB, ape, tailCache, indexerCache,
        queryStartLoc, startOffsets, historyIndices, writeIndices, slotMapping,
        numReqs, numTokens, tailBlocks, tailCap, pageRows, tailPageStrideFloats,
        cacheBlocks, cacheBlockSize, cachePageStrideElems, writeStride, writeWidth,
        hasNorm, speculative, normEps);
    op.Process();
}
