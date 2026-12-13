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

#include "kernel_operator.h"
#include "types.h"

#if defined(ASCEND_PLATFORM_310P) || (defined(__CCE_AICORE__) && (__CCE_AICORE__ < 220))

template <typename scalar_t>
class SGMVShrink {
public:
    using X_T = scalar_t;
    using W_T = scalar_t;
    using Y_T = float;

    static constexpr uint64_t BUFFER_NUM = 1;
    // 7680 keeps the total UB footprint (inQueueX + inQueueW + tmpBufferX +
    // tmpBufferW + ReduceSum work + out) at ~120 KB so it also fits Atlas
    // 310P. A single tile still covers the common hidden sizes (e.g. 2560).
    static constexpr uint64_t TILE_LENGTH = 7680;

public:
    __aicore__ inline SGMVShrink(AscendC::TPipe *pipe) : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ void *x, __gm__ void *weight, __gm__ void *loraIndices, uint32_t loraIndicesSize,
                                __gm__ void *seqLen, uint32_t seqLenSize,
                                __gm__ void *y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim,
                                uint32_t maxLoRARank, int64_t numAdapters, float scale)
    {
        batchSize_ = batchSize;
        numTokensPerCore_ = numTokensPerCore;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        numAdapters_ = numAdapters;
        scale_ = scale;
        singleLoRAWeightLen_ = static_cast<uint64_t>(inputHiddenDim_) * maxLoRARank_;
        incremental_ = inputHiddenDim_ > TILE_LENGTH;
        numSegs_ = loraIndicesSize < seqLenSize ? loraIndicesSize : seqLenSize;

        xGm_.SetGlobalBuffer((__gm__ X_T *)x);
        yOutGm_.SetGlobalBuffer((__gm__ Y_T *)y);
        wGm_.SetGlobalBuffer((__gm__ W_T *)weight);
        loraIndicesGm_.SetGlobalBuffer((__gm__ int64_t *)loraIndices, loraIndicesSize);
        seqLenGm_.SetGlobalBuffer((__gm__ int64_t *)seqLen, seqLenSize);

        pipe_->InitBuffer(inQueueX_, BUFFER_NUM, TILE_LENGTH * sizeof(X_T));
        pipe_->InitBuffer(inQueueW_, BUFFER_NUM, TILE_LENGTH * sizeof(W_T));
        pipe_->InitBuffer(tmpBufferX_, TILE_LENGTH * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, TILE_LENGTH * sizeof(float));
        // ReduceSum needs a temporary buffer that must not overlap its source.
        pipe_->InitBuffer(tmpBufferWork_, TILE_LENGTH * sizeof(float));
        pipe_->InitBuffer(tmpBufferAcc_, 8 * sizeof(float));

        pipe_->InitBuffer(outQueueY_, 1, maxLoRARank_ * sizeof(Y_T));
        pipe_->InitBuffer(outBufferY_, maxLoRARank_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t startIdx = blockIdx * numTokensPerCore_;
        int64_t endIdx = startIdx + numTokensPerCore_;
        if (endIdx > batchSize_) {
            endIdx = batchSize_;
        }
        for (int64_t idx = startIdx; idx < endIdx; idx++) {
            CopyInIndex(idx);
            if (reqLoRAIndex_ < 0 || reqLoRAIndex_ >= numAdapters_) {
                continue;
            }
            reqLoRAWeightOffset_ = static_cast<uint64_t>(reqLoRAIndex_) * singleLoRAWeightLen_;

            if (incremental_) {
                ProcessImpl<true>(idx);
            } else {
                ProcessImpl<false>(idx);
            }

            ScaleOutput();
            CopyOut(idx);
        }
    }

private:
    template <bool INCREMENTAL_MODE>
    __aicore__ inline void ProcessImpl(const int64_t idx)
    {
        AscendC::LocalTensor<float> yOutLocal = outBufferY_.Get<float>();
        if constexpr (!INCREMENTAL_MODE) {
            CopyInX(idx, 0, inputHiddenDim_);
            AscendC::LocalTensor<float> xTmpTensor = tmpBufferX_.Get<float>();
            AscendC::LocalTensor<X_T> xLocal = inQueueX_.DeQue<X_T>();
            Cast(xTmpTensor, xLocal, AscendC::RoundMode::CAST_NONE, inputHiddenDim_);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueX_.FreeTensor(xLocal);
        }

        for (uint32_t i = 0; i < maxLoRARank_; i++) {
            float acc(0);
            for (uint32_t j = 0; j < inputHiddenDim_ / TILE_LENGTH; j++) {
                if constexpr (INCREMENTAL_MODE) {
                    CopyInX(idx, j);
                }
                CopyInW(i, j);
                Compute<INCREMENTAL_MODE>(acc);
            }
            CopyAndComputeLastIteration<INCREMENTAL_MODE>(idx, i, acc);
            yOutLocal.SetValue(i, acc);
        }
    }

    __aicore__ inline void CopyInIndex(const int64_t idx)
    {
        int64_t weightIdx = idx;
        uint32_t i = 0;
        for (; i < numSegs_; i++) {
            int64_t repeatValue = seqLenGm_.GetValue(i);
            if (repeatValue <= 0) {
                continue;
            }
            if (weightIdx >= repeatValue) {
                weightIdx -= repeatValue;
                continue;
            }
            break;
        }
        reqLoRAIndex_ = (i < numSegs_) ? loraIndicesGm_.GetValue(i) : -1;
    }

    __aicore__ inline void CopyInX(const int64_t idx, uint32_t colIdx, uint32_t numElements = TILE_LENGTH)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        DataCopy(xLocal, xGm_[static_cast<uint64_t>(inputHiddenDim_) * idx + colIdx * TILE_LENGTH], numElements);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInW(uint32_t rowIdx, uint32_t colIdx, uint32_t numElements = TILE_LENGTH)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        const uint64_t wOff =
            reqLoRAWeightOffset_ + static_cast<uint64_t>(rowIdx) * inputHiddenDim_ + colIdx * TILE_LENGTH;
        DataCopy(wLocal, wGm_[wOff], numElements);
        inQueueW_.EnQue(wLocal);
    }

    template <bool INCREMENTAL_MODE>
    __aicore__ inline void Compute(float &acc, uint32_t numElements = TILE_LENGTH)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
        AscendC::LocalTensor<float> xTmpTensor = tmpBufferX_.Get<float>();
        AscendC::LocalTensor<float> wTmpTensor = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<float> workTensor = tmpBufferWork_.Get<float>();
        AscendC::LocalTensor<float> accTensor = tmpBufferAcc_.Get<float>();

        if constexpr (INCREMENTAL_MODE) {
            AscendC::LocalTensor<X_T> xLocal = inQueueX_.DeQue<X_T>();
            Cast(xTmpTensor, xLocal, AscendC::RoundMode::CAST_NONE, numElements);
            Cast(wTmpTensor, wLocal, AscendC::RoundMode::CAST_NONE, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueX_.FreeTensor(xLocal);
            inQueueW_.FreeTensor(wLocal);
        } else {
            Cast(wTmpTensor, wLocal, AscendC::RoundMode::CAST_NONE, numElements);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueW_.FreeTensor(wLocal);
        }
        Mul(wTmpTensor, xTmpTensor, wTmpTensor, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        ReduceSum<float>(accTensor, wTmpTensor, workTensor, numElements);
        AscendC::PipeBarrier<PIPE_V>();
#if defined(__CCE_AICORE__)
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
#endif
        acc += accTensor.GetValue(0);
    }

    template <bool INCREMENTAL_MODE>
    __aicore__ inline void CopyAndComputeLastIteration(const int64_t idx, uint32_t rowIdx, float &acc)
    {
        uint32_t colIdx = inputHiddenDim_ / TILE_LENGTH;
        uint32_t remaining = inputHiddenDim_ % TILE_LENGTH;
        if (remaining == 0) {
            return;
        }
        if constexpr (INCREMENTAL_MODE) {
            CopyInX(idx, colIdx, remaining);
        }
        CopyInW(rowIdx, colIdx, remaining);
        Compute<INCREMENTAL_MODE>(acc, remaining);
    }

    __aicore__ inline void ScaleOutput()
    {
        AscendC::LocalTensor<float> yLocal = outBufferY_.Get<float>();
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.AllocTensor<Y_T>();
#if defined(__CCE_AICORE__)
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
#endif
        Muls(yOutLocal, yLocal, scale_, maxLoRARank_);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue<Y_T>(yOutLocal);
    }

    __aicore__ inline void CopyOut(const int64_t idx)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
        uint16_t blockLen = static_cast<uint16_t>(maxLoRARank_ * sizeof(Y_T) / 32);
        DataCopy(yOutGm_[static_cast<uint64_t>(maxLoRARank_) * idx], yOutLocal, {1, blockLen, 0, 0});
        outQueueY_.FreeTensor(yOutLocal);
    }

private:
    AscendC::TPipe *pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX_, inQueueW_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueY_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBufferX_, tmpBufferW_, tmpBufferWork_, tmpBufferAcc_, outBufferY_;
    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<W_T> wGm_;
    AscendC::GlobalTensor<int64_t> loraIndicesGm_;
    AscendC::GlobalTensor<int64_t> seqLenGm_;
    AscendC::GlobalTensor<Y_T> yOutGm_;
    uint32_t batchSize_;
    uint32_t numTokensPerCore_;
    uint32_t inputHiddenDim_;
    uint32_t maxLoRARank_;
    int64_t numAdapters_;
    uint32_t numSegs_;
    float scale_;
    uint64_t singleLoRAWeightLen_;
    int64_t reqLoRAIndex_;
    uint64_t reqLoRAWeightOffset_;
    bool incremental_;
};

extern "C" __global__ __aicore__ void sgmv_shrink_half(__gm__ void* x, __gm__ void* weight,
                                                       __gm__ void* loraIndices, uint32_t loraIndicesSize,
                                                       __gm__ void* seqLen, uint32_t seqLenSize,
                                                       __gm__ void* y, uint32_t batchSize,
                                                       uint32_t numTokensPerCore, uint32_t inputHiddenDim,
                                                       uint32_t maxLoRARank, int64_t numAdapters, float scale)
{
    AscendC::TPipe pipe;
    SGMVShrink<half> op(&pipe);
    op.Init(x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize,
            y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank, numAdapters, scale);
    op.Process();
}

namespace vllm_ascend {
extern void sgmv_shrink_impl(AscendType type, void* stream, void* x, void* weight,
                             void* loraIndices, uint32_t loraIndicesSize,
                             void* seqLen, uint32_t seqLenSize,
                             void* y, uint32_t batchSize, uint32_t aivNum, uint32_t aicNum,
                             uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, float scale)
{
    (void)aicNum;
    if (batchSize == 0 || inputHiddenDim == 0 || maxLoRARank == 0 || aivNum == 0) {
        return;
    }
    uint32_t numTokensPerCore =
        static_cast<uint32_t>((static_cast<uint64_t>(batchSize) + aivNum - 1u) / aivNum);
    uint32_t blockDim =
        static_cast<uint32_t>((static_cast<uint64_t>(batchSize) + numTokensPerCore - 1u) / numTokensPerCore);
    if (type == AscendType::FP16) {
        sgmv_shrink_half<<<blockDim, nullptr, stream>>>(x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize,
                                                        y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank,
                                                        numAdapters, scale);
    }
}
}  // namespace vllm_ascend

#else

#include "lora_shrink_common.h"

#ifdef __DAV_C220_VEC__
#define SGMV_SHRINK_AIV_BODY(TYPE)                                                                                    \
    AscendC::TPipe pipe;                                                                                              \
    vllm_ascend::lora_shrink::LoRAShrinkAIV<TYPE, true> op(&pipe);                                                    \
    op.Init(x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, inputHiddenDim, maxLoRARank,   \
            numAdapters, rankTile, scale);                                                                            \
    op.Process();
#else
#define SGMV_SHRINK_AIV_BODY(TYPE)
#endif

#define SGMV_SHRINK_AIV_DECLARE(TYPE)                                                                                 \
    extern "C" __global__ __aicore__ void sgmv_shrink_aiv_##TYPE(                                                     \
        __gm__ void* x, __gm__ void* weight, __gm__ void* loraIndices, uint32_t loraIndicesSize,                      \
        __gm__ void* seqLen, uint32_t seqLenSize, __gm__ void* y,                                                     \
        uint32_t batchSize, uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, uint32_t rankTile,    \
        float scale)                                                                                                  \
    {                                                                                                                 \
        SGMV_SHRINK_AIV_BODY(TYPE)                                                                                    \
    }

SGMV_SHRINK_AIV_DECLARE(half)
SGMV_SHRINK_AIV_DECLARE(bfloat16_t)

extern "C" __global__ __aicore__ void sgmv_shrink_scale_aiv(
    __gm__ void* loraIndices, uint32_t loraIndicesSize, __gm__ void* seqLen, uint32_t seqLenSize,
    __gm__ void* y, uint32_t batchSize, uint32_t maxLoRARank, int64_t numAdapters, float scale)
{
#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    vllm_ascend::lora_shrink::LoRAShrinkScaleAIV<true> op(&pipe);
    op.Init(loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, maxLoRARank, numAdapters, scale);
    op.Process();
#endif
}

namespace vllm_ascend {
extern void sgmv_shrink_impl(AscendType type, void* stream, void* x, void* weight,
                             void* loraIndices, uint32_t loraIndicesSize,
                             void* seqLen, uint32_t seqLenSize,
                             void* y, uint32_t batchSize, uint32_t aivNum, uint32_t aicNum,
                             uint32_t inputHiddenDim, uint32_t maxLoRARank, int64_t numAdapters, float scale)
{
    if (batchSize == 0 || inputHiddenDim == 0 || maxLoRARank == 0 || aivNum == 0) {
        return;
    }
    const bool useCube =
        (aicNum > 0u) && lora_shrink::ShouldUseCubeShrink(batchSize, inputHiddenDim, maxLoRARank);

    if (useCube) {
        if (type != AscendType::FP16 && type != AscendType::BF16) {
            return;
        }
        const uint32_t nTile = lora_shrink::SelectCubeNTile(batchSize, maxLoRARank, aicNum);
        lora_shrink::launch_sgmv_shrink_cube(
            type, stream, x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, aicNum,
            inputHiddenDim, maxLoRARank, numAdapters, nTile);
        if (scale != 1.0f) {
            const uint32_t scaleCores = (batchSize < aivNum) ? batchSize : aivNum;
            sgmv_shrink_scale_aiv<<<scaleCores, nullptr, stream>>>(
                loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, maxLoRARank, numAdapters, scale);
        }
        return;
    }

    const uint32_t rankTile = lora_shrink::SelectAivRankTile(batchSize, maxLoRARank, aivNum);
    const uint64_t numRankBlocks = (static_cast<uint64_t>(maxLoRARank) + rankTile - 1u) / rankTile;
    const uint64_t totalTasks = static_cast<uint64_t>(batchSize) * numRankBlocks;
    const uint32_t blockDim = (totalTasks < aivNum) ? static_cast<uint32_t>(totalTasks) : aivNum;
    if (type == AscendType::FP16) {
        sgmv_shrink_aiv_half<<<blockDim, nullptr, stream>>>(
            x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, inputHiddenDim,
            maxLoRARank, numAdapters, rankTile, scale);
    } else if (type == AscendType::BF16) {
        sgmv_shrink_aiv_bfloat16_t<<<blockDim, nullptr, stream>>>(
            x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, inputHiddenDim,
            maxLoRARank, numAdapters, rankTile, scale);
    }
}
}  // namespace vllm_ascend

#endif
