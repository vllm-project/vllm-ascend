/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstdint>
#include "kernel_operator.h"
#include "types.h"

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

namespace vllm_ascend {
namespace lora_shrink {

using namespace AscendC;

template <typename T>
__aicore__ inline T MinVal(T a, T b)
{
    return a < b ? a : b;
}

__aicore__ inline uint32_t AlignUpU32(uint32_t x, uint32_t align)
{
    return (x + align - 1u) / align * align;
}

__aicore__ inline bool IsValidAdapterId(int64_t loraId, int64_t numAdapters)
{
    return loraId >= 0 && loraId < numAdapters;
}

// Overflow-safe, batch-clipped SGMV segment end computation shared across AIV, Cube, and Scale paths.
__aicore__ inline uint32_t AdvanceSgmvSegEnd(uint32_t segStart, int64_t segLen, uint32_t batchSize)
{
    if (segLen <= 0 || segStart >= batchSize) {
        return segStart;
    }
    const uint32_t rem = batchSize - segStart;
    const uint32_t add = (segLen >= static_cast<int64_t>(rem)) ? rem : static_cast<uint32_t>(segLen);
    return segStart + add;
}

inline uint32_t SelectAivRankTile(uint32_t batchSize, uint32_t maxLoRARank, uint32_t aivNum)
{
    if (maxLoRARank <= 2u) {
        return maxLoRARank;
    }
    // Prefer largest tile in {8, 4, 2} that still fills most AIV cores so X reuse is maximized.
    if (static_cast<uint64_t>(batchSize) * ((static_cast<uint64_t>(maxLoRARank) + 7u) / 8u) >= aivNum) {
        return (maxLoRARank < 8u) ? maxLoRARank : 8u;
    }
    if (static_cast<uint64_t>(batchSize) * ((static_cast<uint64_t>(maxLoRARank) + 3u) / 4u) >= aivNum) {
        return (maxLoRARank < 4u) ? maxLoRARank : 4u;
    }
    return 2u;
}

// Host dispatch helper: based on real A2/A3 silicon crossover measurements.
//   - Small decode (T < 16) or tiny rank (R < 8) -> 2D-AIV wins cleanly (2x+ faster than Cube at T=1..8).
//   - Medium/large batches (T >= 16, 16-aligned H <= 65535, R >= 8 and (8-aligned or R <= 64)) -> Grouped Cube!
//   - H > 65535 falls back to 2D-AIV because Nd2NzParams::srcDValue is uint16_t.
inline bool ShouldUseCubeShrink(uint32_t batchSize, uint32_t inputHiddenDim, uint32_t maxLoRARank)
{
    if ((inputHiddenDim & 15u) != 0u || inputHiddenDim > 65535u || maxLoRARank == 0u || batchSize < 16u) {
        return false;
    }
    if (maxLoRARank > 64u && (maxLoRARank & 7u) != 0u) {
        return false;
    }
    return maxLoRARank >= 8u;
}

inline uint32_t SelectCubeNTile(uint32_t batchSize, uint32_t maxLoRARank, uint32_t aicNum)
{
    if ((maxLoRARank & 7u) != 0u) {
        return maxLoRARank;
    }
    // Split N=16 for small/medium batches (batchSize <= 16 * aicNum) to raise AIC occupancy and K_TILE=2048.
    // Split N=32 for medium batches (batchSize <= 32 * aicNum) to keep tiles distributed across AICs with K_TILE=1024.
    // Use N=64 for large prefill (batchSize > 32 * aicNum) where M_TILE=128 already provides ample M-tiles.
    if (static_cast<uint64_t>(batchSize) <= static_cast<uint64_t>(aicNum) * 16u && maxLoRARank >= 32u) {
        return 16u;
    }
    if (static_cast<uint64_t>(batchSize) <= static_cast<uint64_t>(aicNum) * 32u && maxLoRARank >= 64u) {
        return 32u;
    }
    return 64u;
}

void launch_bgmv_shrink_cube(
    AscendType type, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize,
    void* y, uint32_t batchSize, uint32_t aicNum, uint32_t inputHiddenDim, uint32_t maxLoRARank,
    int64_t numAdapters, uint32_t nTile);

void launch_sgmv_shrink_cube(
    AscendType type, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize,
    void* seqLen, uint32_t seqLenSize, void* y, uint32_t batchSize, uint32_t aicNum,
    uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, uint32_t nTile);

#if defined(__DAV_C220_VEC__)

// Hazard-free FP32 vector reduction for count <= 2048 (32 repeats).
// Uses three distinct regions: `src` (modified in-place), `reduce` (256 floats), `dst` (scalar at [0]).
__aicore__ inline void ReduceSum2048(
    const LocalTensor<float>& dst, const LocalTensor<float>& src,
    const LocalTensor<float>& reduce, int32_t count)
{
    constexpr int32_t REP_FP32 = 64;
    constexpr int32_t BLK_FP32 = 8;
    if (count <= REP_FP32) {
        WholeReduceSum<float>(dst, src, count, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }
    const int32_t reps = count / REP_FP32;
    const int32_t tail = count % REP_FP32;
    if (tail > 0) {
        Add(src, src, src[reps * REP_FP32], tail, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
    }
    BlockReduceSum<float>(reduce, src, reps, REP_FP32, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    const int32_t reduced = reps * BLK_FP32;  // 8..256
    if (reduced > REP_FP32) {
        const int32_t r2 = reduced / REP_FP32;  // 1..4
        const int32_t t2 = reduced % REP_FP32;
        if (t2 > 0) {
            Add(reduce, reduce, reduce[r2 * REP_FP32], t2, 1, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        BlockReduceSum<float>(src, reduce, r2, REP_FP32, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float>(dst, src, r2 * BLK_FP32, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    } else {
        WholeReduceSum<float>(dst, reduce, reduced, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void CopyInRowSafe(
    const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint64_t elemOffset, uint32_t count)
{
    constexpr uint32_t ELEMS_PER_BLK = 32u / sizeof(T);
    if (((elemOffset & (ELEMS_PER_BLK - 1u)) == 0u) && ((count & (ELEMS_PER_BLK - 1u)) == 0u)) {
        DataCopy(dst, src[elemOffset], count);
    } else {
        DataCopyExtParams params{1u, static_cast<uint32_t>(count * sizeof(T)), 0u, 0u, 0u};
        DataCopyPadExtParams<T> padParams{false, 0u, 0u, static_cast<T>(0)};
        DataCopyPad(dst, src[elemOffset], params, padParams);
    }
}

struct SgmvCursor {
    uint32_t curSeg = 0;
    uint32_t segEnd = 0;
    int64_t curSegLora = -1;
};

__aicore__ inline int64_t ResolveSgmvLoraId(
    SgmvCursor& cursor, uint32_t tok, uint32_t batchSize, uint32_t numSegs,
    const GlobalTensor<int64_t>& seqLenGm, const GlobalTensor<int64_t>& loraIndicesGm)
{
    while (cursor.curSeg < numSegs && tok >= cursor.segEnd && cursor.segEnd < batchSize) {
        const int64_t len = seqLenGm.GetValue(cursor.curSeg);
        const int64_t segLid = loraIndicesGm.GetValue(cursor.curSeg);
        ++cursor.curSeg;
        const uint32_t nextEnd = AdvanceSgmvSegEnd(cursor.segEnd, len, batchSize);
        if (nextEnd > cursor.segEnd) {
            cursor.segEnd = nextEnd;
            cursor.curSegLora = segLid;
        }
    }
    return (tok < cursor.segEnd) ? cursor.curSegLora : -1;
}

// ============================================================================
// Path 1: High-Parallelism 2D-AIV Kernel (K-outer, double-buffered, zero
//         scalar stall inside K-loop, handles arbitrary unaligned H and r).
//         Uses adaptive `rankTile` capped at min(maxLoRARank, 8) so even T=1
//         decode activates up to aivNum (e.g. 40 for r=128) AIV cores, and
//         reduces each K_TILE=2048 chunk in FP32 on PIPE_V (<= 34 KiB UB) to
//         avoid cross-tile lane cancellation.
// ============================================================================
template <typename T, bool IS_SGMV>
class LoRAShrinkAIV {
public:
    static constexpr uint32_t K_TILE = 2048u;
    static constexpr uint32_t MAX_RANK_TILE = 8u;

    __aicore__ inline explicit LoRAShrinkAIV(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        __gm__ void* x, __gm__ void* weight,
        __gm__ void* loraIndices, uint32_t loraIndicesSize,
        __gm__ void* seqLen, uint32_t seqLenSize,
        __gm__ void* y, uint32_t batchSize, uint32_t inputHiddenDim,
        uint32_t maxLoRARank, int64_t numAdapters, uint32_t rankTile, float scale)
    {
        batchSize_ = batchSize;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        numAdapters_ = numAdapters;
        rankTile_ = MinVal(rankTile, MAX_RANK_TILE);
        scale_ = scale;
        singleLoRAWeightLen_ = static_cast<uint64_t>(inputHiddenDim_) * maxLoRARank_;
        numSegs_ = IS_SGMV ? MinVal(loraIndicesSize, seqLenSize) : loraIndicesSize;

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        wGm_.SetGlobalBuffer((__gm__ T*)weight);
        yOutGm_.SetGlobalBuffer((__gm__ float*)y);
        loraIndicesGm_.SetGlobalBuffer((__gm__ int64_t*)loraIndices, loraIndicesSize);
        if constexpr (IS_SGMV) {
            seqLenGm_.SetGlobalBuffer((__gm__ int64_t*)seqLen, seqLenSize);
        }

        const uint32_t kBufElems = AlignUpU32(MinVal(inputHiddenDim_, K_TILE), 16u);

        // Total UB <= 31 KiB (fits 192 KiB with >6x headroom).
        pipe_->InitBuffer(inQueueX_, 1, kBufElems * sizeof(T));
        pipe_->InitBuffer(inQueueW_, 2, kBufElems * sizeof(T));
        pipe_->InitBuffer(xFp32Buf_, kBufElems * sizeof(float));
        pipe_->InitBuffer(wFp32Buf_, kBufElems * sizeof(float));
        pipe_->InitBuffer(reduceBuf_, 256u * sizeof(float));
        // Reserve 8 running-sum 32B blocks (64 floats = 1 full FP32 vector repeat) plus 1 per-K-tile scratch block.
        pipe_->InitBuffer(resBuf_, (MAX_RANK_TILE + 1u) * 8u * sizeof(float));
        pipe_->InitBuffer(outQueueY_, 2, 64u * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t numRankBlocks =
            static_cast<uint32_t>((static_cast<uint64_t>(maxLoRARank_) + rankTile_ - 1u) / rankTile_);
        const uint64_t totalTasks = static_cast<uint64_t>(batchSize_) * numRankBlocks;
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockDim = GetBlockNum();
        if (totalTasks == 0 || blockIdx >= totalTasks) {
            return;
        }

        const uint64_t baseTasks = totalTasks / blockDim;
        const uint64_t tailTasks = totalTasks % blockDim;
        const uint64_t myTasks = baseTasks + (blockIdx < tailTasks ? 1u : 0u);
        const uint64_t taskBegin = static_cast<uint64_t>(blockIdx) * baseTasks +
                                   MinVal<uint64_t>(blockIdx, tailTasks);
        const uint64_t taskEnd = taskBegin + myTasks;

        SgmvCursor cursor;
        LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
        LocalTensor<float> wFp32 = wFp32Buf_.Get<float>();
        LocalTensor<float> reduce = reduceBuf_.Get<float>();
        LocalTensor<float> res = resBuf_.Get<float>();

        for (uint64_t taskId = taskBegin; taskId < taskEnd; ++taskId) {
            const uint32_t tok = static_cast<uint32_t>(taskId / numRankBlocks);
            const uint32_t rb = static_cast<uint32_t>(taskId % numRankBlocks);
            const uint32_t rStart = rb * rankTile_;
            const uint32_t rCnt = MinVal(rankTile_, maxLoRARank_ - rStart);

            int64_t loraId = -1;
            if constexpr (IS_SGMV) {
                loraId = ResolveSgmvLoraId(cursor, tok, batchSize_, numSegs_, seqLenGm_, loraIndicesGm_);
            } else {
                loraId = (tok < numSegs_) ? loraIndicesGm_.GetValue(tok) : -1;
            }
            if (!IsValidAdapterId(loraId, numAdapters_)) {
                continue;
            }
            ComputeRankBlock(tok, rStart, rCnt, loraId, xFp32, wFp32, reduce, res);
        }
    }

private:
    __aicore__ inline void ComputeRankBlock(
        uint32_t tok, uint32_t rStart, uint32_t rCnt, int64_t loraId,
        const LocalTensor<float>& xFp32, const LocalTensor<float>& wFp32,
        const LocalTensor<float>& reduce, const LocalTensor<float>& res)
    {
        const uint64_t xRowBase = static_cast<uint64_t>(tok) * inputHiddenDim_;
        const uint64_t wLoRABase = static_cast<uint64_t>(loraId) * singleLoRAWeightLen_;
        LocalTensor<float> tileRes = res[MAX_RANK_TILE * 8u];
        // Zero all 8 running-sum blocks (64 floats) so lanes 1..7 stay 0.0f for PIPE_V BlockReduceSum packing.
        Duplicate(res, 0.0f, MAX_RANK_TILE * 8u);
        PipeBarrier<PIPE_V>();

        // K-outer loop: X is loaded and cast ONCE per K-tile and reused across all rCnt rows.
        // Each K-tile is reduced on PIPE_V immediately and accumulated into `res[b * 8]`.
        for (uint64_t kOff = 0; kOff < inputHiddenDim_; kOff += K_TILE) {
            const uint32_t curK = static_cast<uint32_t>(MinVal<uint64_t>(K_TILE, inputHiddenDim_ - kOff));
            {
                LocalTensor<T> xLoc = inQueueX_.AllocTensor<T>();
                CopyInRowSafe<T>(xLoc, xGm_, xRowBase + kOff, curK);
                inQueueX_.EnQue(xLoc);
            }
            {
                LocalTensor<T> wLoc = inQueueW_.AllocTensor<T>();
                const uint64_t wOff = wLoRABase + static_cast<uint64_t>(rStart) * inputHiddenDim_ + kOff;
                CopyInRowSafe<T>(wLoc, wGm_, wOff, curK);
                inQueueW_.EnQue(wLoc);
            }
            {
                LocalTensor<T> xLoc = inQueueX_.DeQue<T>();
                Cast(xFp32, xLoc, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                inQueueX_.FreeTensor(xLoc);
            }

            for (uint32_t b = 0; b < rCnt; ++b) {
                LocalTensor<T> wLoc = inQueueW_.DeQue<T>();
                if (b + 1u < rCnt) {
                    LocalTensor<T> wNext = inQueueW_.AllocTensor<T>();
                    const uint64_t wOff =
                        wLoRABase + static_cast<uint64_t>(rStart + b + 1u) * inputHiddenDim_ + kOff;
                    CopyInRowSafe<T>(wNext, wGm_, wOff, curK);
                    inQueueW_.EnQue(wNext);
                }
                Cast(wFp32, wLoc, RoundMode::CAST_NONE, curK);
                PipeBarrier<PIPE_V>();
                inQueueW_.FreeTensor(wLoc);

                Mul(wFp32, xFp32, wFp32, curK);
                PipeBarrier<PIPE_V>();
                if (kOff == 0u) {
                    ReduceSum2048(res[b * 8u], wFp32, reduce, static_cast<int32_t>(curK));
                } else {
                    ReduceSum2048(tileRes, wFp32, reduce, static_cast<int32_t>(curK));
                    Add(res[b * 8u], res[b * 8u], tileRes, 1);
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        // Pack res[0], res[8], ..., res[(rCnt - 1) * 8] contiguously into reduce[0..7] on PIPE_V
        // (zero scalar GetValue/SetValue or V<->S barrier stalls).
        BlockReduceSum<float>(reduce, res, 1, static_cast<int32_t>(MAX_RANK_TILE * 8u), 1, 1, 8);
        PipeBarrier<PIPE_V>();

        LocalTensor<float> yOut = outQueueY_.AllocTensor<float>();
        Muls(yOut, reduce, scale_, static_cast<int32_t>(MAX_RANK_TILE));
        PipeBarrier<PIPE_V>();
        outQueueY_.EnQue(yOut);

        yOut = outQueueY_.DeQue<float>();
        const uint64_t yOff = static_cast<uint64_t>(tok) * maxLoRARank_ + rStart;
        if (((yOff & 7u) == 0u) && ((rCnt & 7u) == 0u)) {
            DataCopy(yOutGm_[yOff], yOut, rCnt);
        } else {
            DataCopyExtParams outParams{1u, static_cast<uint32_t>(rCnt * sizeof(float)), 0u, 0u, 0u};
            DataCopyPad(yOutGm_[yOff], yOut, outParams);
        }
        outQueueY_.FreeTensor(yOut);
    }

    TPipe* pipe_;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 2> inQueueW_;
    TQue<QuePosition::VECOUT, 2> outQueueY_;
    TBuf<TPosition::VECCALC> xFp32Buf_;
    TBuf<TPosition::VECCALC> wFp32Buf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> resBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<int64_t> loraIndicesGm_;
    GlobalTensor<int64_t> seqLenGm_;
    GlobalTensor<float> yOutGm_;
    uint32_t batchSize_;
    uint32_t inputHiddenDim_;
    uint32_t maxLoRARank_;
    int64_t numAdapters_;
    uint32_t rankTile_;
    uint32_t numSegs_;
    uint64_t singleLoRAWeightLen_;
    float scale_;
};

#endif  // defined(__DAV_C220_VEC__)

#if defined(__DAV_C220_CUBE__)

// ============================================================================
// Path 2: Grouped Double-Buffered Cube Kernel (AIC_ONLY, ZERO workspace).
//         - M_TILE = 128, N_TILE_MAX = 64 -> 16 M-tiles at T = 2048 for uniform single-adapter batches.
//         - Fixed L1 pools (A1 = 128 KiB/slot, B1 = 64 KiB/slot; 384 KiB <= 512 KiB)
//           with DYNAMIC `kTile = min(H, A1_ELEMS/mPad, B1_ELEMS/nPad)`:
//             * Contiguous M=128, N=64 -> K_TILE = 512 (2x fewer K-tiles!)
//             * Scattered  M=32,  N=32 -> K_TILE = 1024 (4x fewer Nd2Nz DMAs!)
//             * Scattered  M=16,  N=16 -> K_TILE = 2048 (8x fewer Nd2Nz DMAs!)
//         - Block-striped BGMV bucketing (blockM <= 128) with uniform-adapter
//           fast path, and adjacent-segment merging for SGMV.
// ============================================================================
template <typename T, bool IS_SGMV>
class LoRAShrinkCube {
public:
    static constexpr uint32_t M_TILE = 128u;
    static constexpr uint32_t N_TILE_MAX = 64u;
    static constexpr uint32_t A1_SLOT_ELEMS = 65536u;   // 128 KiB/slot (256 KiB total)
    static constexpr uint32_t B1_SLOT_ELEMS = 32768u;   //  64 KiB/slot (128 KiB total)
    static constexpr uint32_t A2_SLOT_ELEMS = 16384u;   //  32 KiB/slot ( 64 KiB total <= 64 KiB L0A)
    static constexpr uint32_t B2_SLOT_ELEMS = 16384u;   //  32 KiB/slot ( 64 KiB total <= 64 KiB L0B)

    __aicore__ inline explicit LoRAShrinkCube(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        __gm__ void* x, __gm__ void* weight,
        __gm__ void* loraIndices, uint32_t loraIndicesSize,
        __gm__ void* seqLen, uint32_t seqLenSize,
        __gm__ void* y, uint32_t batchSize, uint32_t inputHiddenDim,
        uint32_t maxLoRARank, int64_t numAdapters, uint32_t nTile)
    {
        batchSize_ = batchSize;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        numAdapters_ = numAdapters;
        nTile_ = MinVal(nTile, N_TILE_MAX);
        singleLoRAWeightLen_ = static_cast<uint64_t>(inputHiddenDim_) * maxLoRARank_;
        numSegs_ = IS_SGMV ? MinVal(loraIndicesSize, seqLenSize) : loraIndicesSize;

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        wGm_.SetGlobalBuffer((__gm__ T*)weight);
        yOutGm_.SetGlobalBuffer((__gm__ float*)y);
        loraIndicesGm_.SetGlobalBuffer((__gm__ int64_t*)loraIndices, loraIndicesSize);
        if constexpr (IS_SGMV) {
            seqLenGm_.SetGlobalBuffer((__gm__ int64_t*)seqLen, seqLenSize);
        }

        // L1: 256 KiB (A1) + 128 KiB (B1) = 384 KiB <= 512 KiB
        // L0A: 64 KiB (2x32 KiB), L0B: 64 KiB (2x32 KiB), L0C: 64 KiB (2x32 KiB <= 128 KiB)
        pipe_->InitBuffer(inQueueA1_, 2, A1_SLOT_ELEMS * sizeof(T));
        pipe_->InitBuffer(inQueueB1_, 2, B1_SLOT_ELEMS * sizeof(T));
        pipe_->InitBuffer(inQueueA2_, 2, A2_SLOT_ELEMS * sizeof(T));
        pipe_->InitBuffer(inQueueB2_, 2, B2_SLOT_ELEMS * sizeof(T));
        pipe_->InitBuffer(outQueueCO1_, 2, M_TILE * N_TILE_MAX * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t numCores = GetBlockNum();
        const uint32_t numNTiles =
            static_cast<uint32_t>((static_cast<uint64_t>(maxLoRARank_) + nTile_ - 1u) / nTile_);

        if constexpr (IS_SGMV) {
            ProcessSgmv(coreIdx, numCores, numNTiles);
        } else {
            ProcessBgmv(coreIdx, numCores, numNTiles);
        }
    }

private:
    __aicore__ inline void LoadKTile(
        uint64_t wLoRABase, uint32_t nStart, uint32_t curN, uint32_t nPad,
        uint32_t curM, uint32_t mPad, uint32_t kOff, uint32_t curK,
        bool isContig, uint32_t tok0, const uint32_t* rows)
    {
        LocalTensor<T> a1 = inQueueA1_.AllocTensor<T>();
        if (isContig) {
            Nd2NzParams pA;
            pA.ndNum = 1;
            pA.nValue = curM;
            pA.dValue = curK;
            pA.srcNdMatrixStride = 0;
            pA.srcDValue = inputHiddenDim_;
            pA.dstNzC0Stride = mPad;
            pA.dstNzNStride = 1;
            pA.dstNzMatrixStride = 0;
            DataCopy(a1, xGm_[static_cast<uint64_t>(tok0) * inputHiddenDim_ + kOff], pA);
        } else {
            Nd2NzParams pA;
            pA.ndNum = 1;
            pA.nValue = 1;
            pA.dValue = curK;
            pA.srcNdMatrixStride = 0;
            pA.srcDValue = inputHiddenDim_;
            pA.dstNzC0Stride = mPad;
            pA.dstNzNStride = 1;
            pA.dstNzMatrixStride = 0;
            for (uint32_t m = 0; m < curM; ++m) {
                const uint64_t xOff = static_cast<uint64_t>(rows[m]) * inputHiddenDim_ + kOff;
                DataCopy(a1[m * 16u], xGm_[xOff], pA);
            }
        }
        if (curM < mPad) {
            InitConstValueParams<T> zA(
                static_cast<uint16_t>(curK >> 4), static_cast<uint16_t>(mPad - curM),
                static_cast<uint16_t>(curM), static_cast<T>(0));
            InitConstValue(a1[curM * 16u], zA);
        }
        inQueueA1_.EnQue(a1);

        LocalTensor<T> b1 = inQueueB1_.AllocTensor<T>();
        Nd2NzParams pB;
        pB.ndNum = 1;
        pB.nValue = curN;
        pB.dValue = curK;
        pB.srcNdMatrixStride = 0;
        pB.srcDValue = inputHiddenDim_;
        pB.dstNzC0Stride = nPad;
        pB.dstNzNStride = 1;
        pB.dstNzMatrixStride = 0;
        const uint64_t wOff = wLoRABase + static_cast<uint64_t>(nStart) * inputHiddenDim_ + kOff;
        DataCopy(b1, wGm_[wOff], pB);
        if (curN < nPad) {
            InitConstValueParams<T> zB(
                static_cast<uint16_t>(curK >> 4), static_cast<uint16_t>(nPad - curN),
                static_cast<uint16_t>(curN), static_cast<T>(0));
            InitConstValue(b1[curN * 16u], zB);
        }
        inQueueB1_.EnQue(b1);
    }

    __aicore__ inline void RunCubeTile(
        int64_t loraId, uint32_t nStart, uint32_t curN,
        bool isContig, uint32_t tok0, uint32_t curM, const uint32_t* rows)
    {
        const uint32_t mPad = AlignUpU32(curM, 16u);
        const uint32_t nPad = AlignUpU32(curN, 16u);
        const uint32_t m1 = mPad >> 4;
        const uint32_t n1 = nPad >> 4;

        // Maximize K-tile dynamically within fixed A1/B1 pools (multiple of 16, up to 2048).
        uint32_t kTile = MinVal(A1_SLOT_ELEMS / mPad, B1_SLOT_ELEMS / nPad);
        kTile = (kTile >> 4) << 4;
        if (kTile > 2048u) kTile = 2048u;
        if (kTile < 16u) kTile = 16u;

        // Maximize L0 sub-step K dynamically within A2/B2 pools (multiple of 16, <= kTile).
        // Also ensure repeatTimes = kl1 * n1 <= 255 (max 8-bit LoadData repeat count!).
        uint32_t kL0 = MinVal(A2_SLOT_ELEMS / mPad, B2_SLOT_ELEMS / nPad);
        const uint32_t maxKL0ByRep = (255u / n1) << 4;
        kL0 = MinVal(kL0, maxKL0ByRep);
        kL0 = MinVal(kL0, kTile);
        kL0 = (kL0 >> 4) << 4;
        if (kL0 < 16u) kL0 = 16u;

        const uint64_t wLoRABase = static_cast<uint64_t>(loraId) * singleLoRAWeightLen_;
        const uint32_t numKTiles = (inputHiddenDim_ + kTile - 1u) / kTile;

        LoadKTile(wLoRABase, nStart, curN, nPad, curM, mPad, 0u,
                  MinVal(kTile, inputHiddenDim_), isContig, tok0, rows);

        LocalTensor<float> c1 = outQueueCO1_.AllocTensor<float>();

        for (uint32_t kt = 0; kt < numKTiles; ++kt) {
            const uint32_t kOff = kt * kTile;
            const uint32_t curK = MinVal(kTile, inputHiddenDim_ - kOff);
            if (kt + 1u < numKTiles) {
                const uint32_t nextKOff = (kt + 1u) * kTile;
                LoadKTile(wLoRABase, nStart, curN, nPad, curM, mPad, nextKOff,
                          MinVal(kTile, inputHiddenDim_ - nextKOff), isContig, tok0, rows);
            }

            LocalTensor<T> a1 = inQueueA1_.DeQue<T>();
            LocalTensor<T> b1 = inQueueB1_.DeQue<T>();

            for (uint32_t kl = 0; kl < curK; kl += kL0) {
                const uint32_t curKL = MinVal(kL0, curK - kl);
                const uint32_t kl1 = curKL >> 4;
                const uint32_t kOff1 = kl >> 4;

                LocalTensor<T> a2 = inQueueA2_.AllocTensor<T>();
                for (uint32_t im = 0; im < m1; ++im) {
                    LoadData2DParams lpA;
                    lpA.startIndex = 0;
                    lpA.repeatTimes = kl1;
                    lpA.srcStride = m1;
                    lpA.dstGap = 0;
                    lpA.ifTranspose = false;
                    LoadData(a2[im * kl1 * 256u], a1[(kOff1 * m1 + im) * 256u], lpA);
                }
                inQueueA2_.EnQue(a2);

                LocalTensor<T> b2 = inQueueB2_.AllocTensor<T>();
                LoadData2DParams lpB;
                lpB.startIndex = 0;
                lpB.repeatTimes = kl1 * n1;
                lpB.srcStride = 1;
                lpB.dstGap = 0;
                lpB.ifTranspose = false;
                LoadData(b2, b1[kOff1 * n1 * 256u], lpB);
                inQueueB2_.EnQue(b2);

                a2 = inQueueA2_.DeQue<T>();
                b2 = inQueueB2_.DeQue<T>();

                MmadParams mp;
                mp.m = mPad;
                mp.n = nPad;
                mp.k = curKL;
                mp.cmatrixInitVal = (kt == 0u && kl == 0u);
                mp.cmatrixSource = false;
                Mmad(c1, a2, b2, mp);
                PipeBarrier<PIPE_M>();

                inQueueA2_.FreeTensor(a2);
                inQueueB2_.FreeTensor(b2);
            }

            inQueueA1_.FreeTensor(a1);
            inQueueB1_.FreeTensor(b1);
        }

        outQueueCO1_.EnQue(c1);
        c1 = outQueueCO1_.DeQue<float>();
        StoreCubeTile(c1, nStart, curN, curM, mPad, isContig, tok0, rows);
        outQueueCO1_.FreeTensor(c1);
    }

    __aicore__ inline void StoreCubeTile(
        const LocalTensor<float>& c1, uint32_t nStart, uint32_t curN, uint32_t curM, uint32_t mPad,
        bool isContig, uint32_t tok0, const uint32_t* rows)
    {
        if (isContig) {
            FixpipeParamsV220 fp;
            fp.nSize = curN;
            fp.mSize = curM;
            fp.srcStride = mPad;
            fp.dstStride = maxLoRARank_;
            fp.ndNum = 1;
            Fixpipe(yOutGm_[static_cast<uint64_t>(tok0) * maxLoRARank_ + nStart], c1, fp);
        } else {
            FixpipeParamsV220 fp;
            fp.nSize = curN;
            fp.mSize = 1;
            fp.srcStride = mPad;
            fp.dstStride = maxLoRARank_;
            fp.ndNum = 1;
            for (uint32_t m = 0; m < curM; ++m) {
                const uint64_t yOff = static_cast<uint64_t>(rows[m]) * maxLoRARank_ + nStart;
                Fixpipe(yOutGm_[yOff], c1[m * 16u], fp);
            }
        }
    }

    __aicore__ inline void ProcessSgmv(uint32_t coreIdx, uint32_t numCores, uint32_t numNTiles)
    {
        uint64_t taskIdx = 0;
        uint32_t tokCursor = 0;
        uint32_t s = 0;
        while (s < numSegs_ && tokCursor < batchSize_) {
            int64_t segLen = seqLenGm_.GetValue(s);
            int64_t loraId = loraIndicesGm_.GetValue(s);
            ++s;
            const uint32_t segStart = tokCursor;
            uint32_t segEnd = AdvanceSgmvSegEnd(tokCursor, segLen, batchSize_);
            if (segEnd == segStart) {
                continue;
            }
            tokCursor = segEnd;
            if (!IsValidAdapterId(loraId, numAdapters_)) {
                continue;
            }
            while (s < numSegs_ && tokCursor < batchSize_) {
                int64_t nextLen = seqLenGm_.GetValue(s);
                int64_t nextLora = loraIndicesGm_.GetValue(s);
                if (nextLen <= 0) {
                    ++s;
                    continue;
                }
                if (nextLora != loraId) {
                    break;
                }
                segEnd = AdvanceSgmvSegEnd(tokCursor, nextLen, batchSize_);
                tokCursor = segEnd;
                ++s;
            }

            const uint32_t totalM = segEnd - segStart;
            for (uint64_t mOff = 0; mOff < totalM; mOff += M_TILE) {
                const uint32_t curM = static_cast<uint32_t>(MinVal<uint64_t>(M_TILE, totalM - mOff));
                for (uint32_t nt = 0; nt < numNTiles; ++nt) {
                    if ((taskIdx % numCores) == coreIdx) {
                        const uint32_t nStart = nt * nTile_;
                        const uint32_t curN = MinVal(nTile_, maxLoRARank_ - nStart);
                        RunCubeTile(loraId, nStart, curN, true, segStart + static_cast<uint32_t>(mOff), curM, nullptr);
                    }
                    ++taskIdx;
                }
            }
        }
    }

    __aicore__ inline void EmitBgmvTile(
        int64_t lid, uint32_t curM, const uint32_t* rows,
        uint32_t coreIdx, uint32_t numCores, uint32_t numNTiles, uint64_t& taskIdx)
    {
        const bool isContig = (rows[curM - 1u] - rows[0] == curM - 1u);
        for (uint32_t nt = 0; nt < numNTiles; ++nt) {
            if ((taskIdx % numCores) == coreIdx) {
                const uint32_t nStart = nt * nTile_;
                const uint32_t curN = MinVal(nTile_, maxLoRARank_ - nStart);
                RunCubeTile(lid, nStart, curN, isContig, rows[0], curM, rows);
            }
            ++taskIdx;
        }
    }

    __aicore__ inline bool LoadBgmvBlockIds(
        uint32_t bBase, uint32_t bLen, int64_t* ids, bool* visited)
    {
        const int64_t firstLid = loraIndicesGm_.GetValue(bBase);
        ids[0] = firstLid;
        visited[0] = !IsValidAdapterId(firstLid, numAdapters_);
        bool allSame = !visited[0];
        for (uint32_t i = 1; i < bLen; ++i) {
            const int64_t lid = loraIndicesGm_.GetValue(bBase + i);
            ids[i] = lid;
            visited[i] = !IsValidAdapterId(lid, numAdapters_);
            if (lid != firstLid) {
                allSame = false;
            }
        }
        return allSame;
    }

    __aicore__ inline uint32_t CollectAdapterRows(
        uint32_t bBase, uint32_t bLen, uint32_t& scanPos, int64_t lid, uint32_t maxTileM,
        const int64_t* ids, bool* visited, uint32_t* rows)
    {
        uint32_t curM = 0;
        for (; scanPos < bLen && curM < maxTileM; ++scanPos) {
            if (!visited[scanPos] && ids[scanPos] == lid) {
                visited[scanPos] = true;
                rows[curM++] = bBase + scanPos;
            }
        }
        return curM;
    }

    __aicore__ inline void ProcessBgmvSmall(
        uint32_t validTokens, uint32_t coreIdx, uint32_t numCores, uint32_t numNTiles)
    {
        int64_t allLora[M_TILE];
        bool visited[M_TILE];
        uint32_t rows[M_TILE];
        LoadBgmvBlockIds(0u, validTokens, allLora, visited);

        constexpr uint32_t MAX_SMALL_TILE_M = 32u;
        uint64_t taskIdx = 0;
        for (uint32_t i = 0; i < validTokens; ++i) {
            if (visited[i]) {
                continue;
            }
            const int64_t lid = allLora[i];
            uint32_t scanPos = i;
            while (scanPos < validTokens) {
                const uint32_t curM = CollectAdapterRows(
                    0u, validTokens, scanPos, lid, MAX_SMALL_TILE_M, allLora, visited, rows);
                if (curM > 0) {
                    EmitBgmvTile(lid, curM, rows, coreIdx, numCores, numNTiles, taskIdx);
                }
            }
        }
    }

    __aicore__ inline void ProcessBgmvBlock(
        uint32_t bBase, uint32_t bLen, uint32_t nStart, uint32_t curN)
    {
        int64_t blkLora[M_TILE];
        bool visited[M_TILE];
        uint32_t rows[M_TILE];
        if (LoadBgmvBlockIds(bBase, bLen, blkLora, visited)) {
            // Contiguous uniform-adapter fast path: zero bucketing overhead, 1 single Cube tile!
            RunCubeTile(blkLora[0], nStart, curN, true, bBase, bLen, nullptr);
            return;
        }
        for (uint32_t i = 0; i < bLen; ++i) {
            if (visited[i]) {
                continue;
            }
            const int64_t lid = blkLora[i];
            uint32_t scanPos = i;
            const uint32_t curM = CollectAdapterRows(bBase, bLen, scanPos, lid, bLen, blkLora, visited, rows);
            if (curM > 0) {
                const bool isContig = (rows[curM - 1u] - rows[0] == curM - 1u);
                RunCubeTile(lid, nStart, curN, isContig, rows[0], curM, rows);
            }
        }
    }

    __aicore__ inline void ProcessBgmv(uint32_t coreIdx, uint32_t numCores, uint32_t numNTiles)
    {
        const uint32_t validTokens = MinVal(batchSize_, numSegs_);
        if (validTokens == 0) {
            return;
        }
        // Small batch (validTokens <= 128): global adapter bucketing across all tokens.
        if (validTokens <= M_TILE) {
            ProcessBgmvSmall(validTokens, coreIdx, numCores, numNTiles);
            return;
        }

        // Medium/large batch (validTokens > 128): partition tokens into fixed-size blocks
        // so each AIC core only reads indices for its own blocks (<= 128 reads per block).
        uint32_t blockM = M_TILE;
        if (static_cast<uint64_t>(validTokens) <= static_cast<uint64_t>(numCores) * 32u) {
            blockM = 32u;
        } else if (static_cast<uint64_t>(validTokens) <= static_cast<uint64_t>(numCores) * 64u) {
            blockM = 64u;
        }
        const uint32_t numBlocks =
            static_cast<uint32_t>((static_cast<uint64_t>(validTokens) + blockM - 1u) / blockM);
        const uint64_t totalTasks = static_cast<uint64_t>(numBlocks) * numNTiles;

        for (uint64_t tid = coreIdx; tid < totalTasks; tid += numCores) {
            const uint32_t b = static_cast<uint32_t>(tid / numNTiles);
            const uint32_t nt = static_cast<uint32_t>(tid % numNTiles);
            const uint32_t nStart = nt * nTile_;
            const uint32_t curN = MinVal(nTile_, maxLoRARank_ - nStart);
            const uint32_t bBase = b * blockM;
            const uint32_t bLen = MinVal(blockM, validTokens - bBase);
            ProcessBgmvBlock(bBase, bLen, nStart, curN);
        }
    }

    TPipe* pipe_;
    TQue<QuePosition::A1, 2> inQueueA1_;
    TQue<QuePosition::B1, 2> inQueueB1_;
    TQue<QuePosition::A2, 2> inQueueA2_;
    TQue<QuePosition::B2, 2> inQueueB2_;
    TQue<QuePosition::CO1, 2> outQueueCO1_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<int64_t> loraIndicesGm_;
    GlobalTensor<int64_t> seqLenGm_;
    GlobalTensor<float> yOutGm_;
    uint32_t batchSize_;
    uint32_t inputHiddenDim_;
    uint32_t maxLoRARank_;
    int64_t numAdapters_;
    uint32_t nTile_;
    uint32_t numSegs_;
    uint64_t singleLoRAWeightLen_;
};

#endif  // defined(__DAV_C220_CUBE__)

#if defined(__DAV_C220_VEC__)

// ============================================================================
// Lightweight AIV scale epilogue (only launched when Cube path runs & scale != 1.0f).
// ============================================================================
template <bool IS_SGMV>
class LoRAShrinkScaleAIV {
public:
    static constexpr uint32_t TILE_ELEMS = 4096u;  // 2 * 2 * 16 KiB = 64 KiB fixed UB for any R.

    __aicore__ inline explicit LoRAShrinkScaleAIV(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        __gm__ void* loraIndices, uint32_t loraIndicesSize,
        __gm__ void* seqLen, uint32_t seqLenSize,
        __gm__ void* y, uint32_t batchSize, uint32_t maxLoRARank, int64_t numAdapters, float scale)
    {
        batchSize_ = batchSize;
        maxLoRARank_ = maxLoRARank;
        numAdapters_ = numAdapters;
        scale_ = scale;
        numSegs_ = IS_SGMV ? MinVal(loraIndicesSize, seqLenSize) : loraIndicesSize;
        yGm_.SetGlobalBuffer((__gm__ float*)y);
        loraIndicesGm_.SetGlobalBuffer((__gm__ int64_t*)loraIndices, loraIndicesSize);
        if constexpr (IS_SGMV) {
            seqLenGm_.SetGlobalBuffer((__gm__ int64_t*)seqLen, seqLenSize);
        }
        const uint32_t tileAligned = AlignUpU32(MinVal(maxLoRARank_, TILE_ELEMS), 64u);
        pipe_->InitBuffer(inQueue_, 2, tileAligned * sizeof(float));
        pipe_->InitBuffer(outQueue_, 2, tileAligned * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t coreIdx = GetBlockIdx();
        const uint32_t numCores = GetBlockNum();
        const uint32_t base = batchSize_ / numCores;
        const uint32_t tail = batchSize_ % numCores;
        const uint32_t myRows = base + (coreIdx < tail ? 1u : 0u);
        const uint32_t rBegin = coreIdx * base + MinVal(coreIdx, tail);
        const uint32_t rEnd = rBegin + myRows;
        if (rBegin >= rEnd) {
            return;
        }

        SgmvCursor cursor;
        for (uint32_t tok = rBegin; tok < rEnd; ++tok) {
            int64_t lid = -1;
            if constexpr (IS_SGMV) {
                lid = ResolveSgmvLoraId(cursor, tok, batchSize_, numSegs_, seqLenGm_, loraIndicesGm_);
            } else {
                lid = (tok < numSegs_) ? loraIndicesGm_.GetValue(tok) : -1;
            }
            if (!IsValidAdapterId(lid, numAdapters_)) {
                continue;
            }

            const uint64_t rowBase = static_cast<uint64_t>(tok) * maxLoRARank_;
            for (uint64_t colOff = 0; colOff < maxLoRARank_; colOff += TILE_ELEMS) {
                const uint32_t curLen = static_cast<uint32_t>(MinVal<uint64_t>(TILE_ELEMS, maxLoRARank_ - colOff));
                const uint64_t off = rowBase + colOff;
                const bool aligned = ((off & 7u) == 0u) && ((curLen & 7u) == 0u);

                LocalTensor<float> inLoc = inQueue_.AllocTensor<float>();
                const uint32_t alignedLen = AlignUpU32(curLen, 8u);
                if (aligned) {
                    DataCopy(inLoc, yGm_[off], curLen);
                } else {
                    DataCopyExtParams p{1u, static_cast<uint32_t>(curLen * sizeof(float)), 0u, 0u, 0u};
                    DataCopyPadExtParams<float> padP{true, 0u, static_cast<uint8_t>(alignedLen - curLen), 0.0f};
                    DataCopyPad(inLoc, yGm_[off], p, padP);
                }
                inQueue_.EnQue(inLoc);

                inLoc = inQueue_.DeQue<float>();
                LocalTensor<float> outLoc = outQueue_.AllocTensor<float>();
                Muls(outLoc, inLoc, scale_, static_cast<int32_t>(alignedLen));
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(inLoc);
                outQueue_.EnQue(outLoc);

                outLoc = outQueue_.DeQue<float>();
                if (aligned) {
                    DataCopy(yGm_[off], outLoc, curLen);
                } else {
                    DataCopyExtParams p{1u, static_cast<uint32_t>(curLen * sizeof(float)), 0u, 0u, 0u};
                    DataCopyPad(yGm_[off], outLoc, p);
                }
                outQueue_.FreeTensor(outLoc);
            }
        }
    }

private:
    TPipe* pipe_;
    TQue<QuePosition::VECIN, 2> inQueue_;
    TQue<QuePosition::VECOUT, 2> outQueue_;
    GlobalTensor<int64_t> loraIndicesGm_;
    GlobalTensor<int64_t> seqLenGm_;
    GlobalTensor<float> yGm_;
    uint32_t batchSize_;
    uint32_t maxLoRARank_;
    int64_t numAdapters_;
    uint32_t numSegs_;
    float scale_;
};

#endif  // defined(__DAV_C220_VEC__)

}  // namespace lora_shrink
}  // namespace vllm_ascend

#endif
