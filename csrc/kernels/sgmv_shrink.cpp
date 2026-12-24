/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

template <typename scalar_t>
class SGMVShrink {
public:
    using X_T = scalar_t;
    using W_T = scalar_t;
    using Y_T = float;

    static constexpr uint64_t BUFFER_NUM = 1;
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    // 7680 keeps the total UB footprint (inQueueX + inQueueW + tmpBufferX +
    // tmpBufferW + ReduceSum work + out) at ~120 KB so it also fits Atlas
    // 310P. A single tile still covers the common hidden sizes (e.g. 2560).
    static constexpr uint64_t TILE_LENGTH = 7680;
#else
    static constexpr uint64_t TILE_LENGTH = 11776;  // optimal performance tile length
#endif

public:
    __aicore__ inline SGMVShrink(AscendC::TPipe *pipe) : pipe_(pipe) {}
    __aicore__ inline void Init(__gm__ void *x, __gm__ void *weight, __gm__ void *loraIndices, uint32_t loraIndicesSize,
                                __gm__ void *seqLen, uint32_t seqLenSize,
                                __gm__ void *y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim,
                                uint32_t maxLoRARank, float scale)
    {
        batchSize_ =  batchSize;
        numTokensPerCore_ = numTokensPerCore;
        inputHiddenDim_ = inputHiddenDim;
        maxLoRARank_ = maxLoRARank;
        scale_ = scale;
        singleLoRAWeightLen_ = inputHiddenDim_ * maxLoRARank_;
        incremental_ = inputHiddenDim_ > TILE_LENGTH;

        xGm_.SetGlobalBuffer((__gm__ X_T *)x);
        yOutGm_.SetGlobalBuffer((__gm__ Y_T *)y);
        wGm_.SetGlobalBuffer((__gm__ W_T *)weight);
        loraIndicesGm_.SetGlobalBuffer((__gm__ int64_t *)loraIndices, loraIndicesSize);
        seqLenGm_.SetGlobalBuffer((__gm__ int64_t *)seqLen, seqLenSize);

        pipe_->InitBuffer(inQueueX_, BUFFER_NUM, TILE_LENGTH * sizeof(X_T));
        pipe_->InitBuffer(inQueueW_, BUFFER_NUM, TILE_LENGTH * sizeof(W_T));
        pipe_->InitBuffer(tmpBufferX_, TILE_LENGTH * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, TILE_LENGTH * sizeof(float));
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        // ReduceSum needs a temporary buffer that must not overlap its source.
        pipe_->InitBuffer(tmpBufferWork_, TILE_LENGTH * sizeof(float));
        pipe_->InitBuffer(tmpBufferAcc_, maxLoRARank_ * sizeof(float));
#endif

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
            // set up LoRA index
            CopyInIndex(idx);
            if (reqLoRAIndex_ < 0) {
                continue;
            }
            reqLoRAWeightOffset_ = reqLoRAIndex_ * singleLoRAWeightLen_;

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
            ProcessRows310P(idx);
#else
            if (incremental_) {
                ProcessImpl<true>(idx);
            } else {
                ProcessImpl<false>(idx);
            }

            ScaleOutput();
#endif
            CopyOut(idx);
        }
    }

private:
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
    // DataCopy on 310P transfers complete 32-byte blocks only.
    __aicore__ inline void LoadRow310P(AscendC::LocalTensor<X_T> dst, AscendC::GlobalTensor<X_T> src,
                                       uint32_t count)
    {
        constexpr uint32_t elements = 32 / sizeof(X_T);
        const uint32_t aligned = count / elements * elements;
        if (aligned != 0) {
            DataCopy(dst, src, aligned);
        }
        if (aligned != count) {
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
            for (uint32_t i = aligned; i < count; ++i) {
                dst.SetValue(i, src.GetValue(i));
            }
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
        }
    }

    __aicore__ inline void ProcessRows310P(int64_t idx)
    {
        auto out = outBufferY_.Get<float>();
        auto tile = tmpBufferAcc_.Get<float>();
        for (uint32_t col = 0, offset = 0; offset < inputHiddenDim_; ++col, offset += TILE_LENGTH) {
            const uint32_t left = inputHiddenDim_ - offset;
            const uint32_t width = left < TILE_LENGTH ? left : TILE_LENGTH;
            ReduceTile310P(idx, col, width, col == 0 ? out : tile);
            if (col != 0) {
                Add(out, out, tile, maxLoRARank_);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        auto result = outQueueY_.AllocTensor<Y_T>();
        Muls(result, out, scale_, maxLoRARank_);
        AscendC::PipeBarrier<PIPE_V>();
        outQueueY_.EnQue<Y_T>(result);
    }

    __aicore__ inline void ReduceTile310P(int64_t idx, uint32_t col, uint32_t width,
                                         AscendC::LocalTensor<float> out)
    {
        constexpr uint32_t lanes = 256 / sizeof(float);
        constexpr uint32_t block = 32 / sizeof(float);
        const uint32_t partials = width < lanes ? 1 : width / lanes;
        const uint8_t stride = (partials + block - 1) / block;
        const uint32_t pitch = stride * block;
        // Only combine consecutive rows when their partial sums need no padding.
        const uint32_t rows = width == inputHiddenDim_ && width * 2 <= TILE_LENGTH &&
                              width == pitch * lanes && maxLoRARank_ % 2 == 0 ? 2 : 1;
        const uint32_t count = rows * width;
        auto x = tmpBufferX_.Get<float>();
        auto w = tmpBufferW_.Get<float>();
        auto sums = tmpBufferWork_.Get<float>();
        CopyInX(idx, col, width);
        auto xLocal = inQueueX_.DeQue<X_T>();
        Cast(x, xLocal, AscendC::RoundMode::CAST_NONE, width);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueX_.FreeTensor(xLocal);
        if (rows == 2) {
            Adds(x[width], x, 0.0f, width);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Each row starts at a block boundary; the reduction mask excludes padding.
        constexpr uint32_t maxPitch = (TILE_LENGTH / lanes + block - 1) / block * block;
        constexpr uint32_t batch = TILE_LENGTH / maxPitch;
        for (uint32_t first = 0; first < maxLoRARank_; first += batch) {
            const uint32_t left = maxLoRARank_ - first;
            const uint8_t repeats = left < batch ? left : batch;
            for (uint32_t row = 0; row < repeats; row += rows) {
                CopyInW(first + row, col, count);
                auto weights = inQueueW_.DeQue<W_T>();
                Cast(w, weights, AscendC::RoundMode::CAST_NONE, count);
                AscendC::PipeBarrier<PIPE_V>();
                inQueueW_.FreeTensor(weights);
                Mul(w, x, w, count);
                AscendC::PipeBarrier<PIPE_V>();
                if (count < lanes) {
                    AscendC::WholeReduceSum(sums[row * pitch], w, count, 1, 1, 1, 8);
                } else {
                    // Fold any incomplete repeat into the first vector without reading past the tile.
                    if (count % lanes != 0) {
                        Add(w, w, w[count / lanes * lanes], count % lanes);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::WholeReduceSum(sums[row * pitch], w, lanes, count / lanes, 1, 1, 8);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            if (partials > lanes) {
                const AscendC::BinaryRepeatParams params = {1, 1, 1, stride, stride, stride};
                AscendC::Add(sums, sums, sums[lanes], partials - lanes, repeats, params);
                AscendC::PipeBarrier<PIPE_V>();
            }
            const uint32_t mask = partials > lanes ? lanes : partials;
            AscendC::WholeReduceSum(out[first], sums, mask, repeats, 1, 1, stride);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
#endif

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

        for (int i = 0; i < maxLoRARank_; i++) {
            float acc(0);
            for (int32_t j = 0; j < inputHiddenDim_ / TILE_LENGTH; j++) {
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
        // look up the LoRA index
        int64_t weightIdx = idx;
        uint64_t i = 0;
        for (; i < seqLenGm_.GetSize(); i++) {
            int64_t repeatValue = seqLenGm_.GetValue(i);
            if (weightIdx >= repeatValue) {
                weightIdx -= repeatValue;
                continue;
            }
            break;
        }
        reqLoRAIndex_ = (i < seqLenGm_.GetSize()) ? loraIndicesGm_.GetValue(i) : -1;
    }

    template <typename T>
    __aicore__ inline void CopyInTile(AscendC::LocalTensor<T> &dst, const AscendC::GlobalTensor<T> &src,
                                      uint64_t offset, int32_t numElements)
    {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        // LoadRow310P uses DataCopy on Atlas 310P, where DataCopyPad is not
        // supported; the host binding enforces 16-element alignment on 310P.
        LoadRow310P(dst, src[offset], static_cast<uint32_t>(numElements));
#else
        constexpr uint32_t kElementsPerBlock = 32 / sizeof(T);
        uint32_t tail = static_cast<uint32_t>(numElements) % kElementsPerBlock;
        uint8_t rightPad = static_cast<uint8_t>((kElementsPerBlock - tail) % kElementsPerBlock);
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(numElements * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{rightPad > 0, 0, rightPad, static_cast<T>(0)};
        DataCopyPad(dst, src[offset], copyParams, padParams);
#endif
    }

    __aicore__ inline void CopyInX(const int64_t idx, int32_t colIdx, int32_t numElements = TILE_LENGTH)
    {
        AscendC::LocalTensor<X_T> xLocal = inQueueX_.AllocTensor<X_T>();
        uint64_t offset = static_cast<uint64_t>(inputHiddenDim_) * static_cast<uint64_t>(idx) +
                          static_cast<uint64_t>(colIdx) * TILE_LENGTH;
        CopyInTile(xLocal, xGm_, offset, numElements);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInW(int32_t rowIdx, int32_t colIdx, int32_t numElements = TILE_LENGTH)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.AllocTensor<W_T>();
        uint64_t offset = reqLoRAWeightOffset_ +
                          static_cast<uint64_t>(rowIdx) * static_cast<uint64_t>(inputHiddenDim_) +
                          static_cast<uint64_t>(colIdx) * TILE_LENGTH;
        CopyInTile(wLocal, wGm_, offset, numElements);
        inQueueW_.EnQue(wLocal);
    }

    template <bool INCREMENTAL_MODE>
    __aicore__ inline void Compute(float &acc, int32_t numElements = TILE_LENGTH)
    {
        AscendC::LocalTensor<W_T> wLocal = inQueueW_.DeQue<W_T>();
        AscendC::LocalTensor<float> xTmpTensor = tmpBufferX_.Get<float>();
        AscendC::LocalTensor<float> wTmpTensor = tmpBufferW_.Get<float>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        AscendC::LocalTensor<float> workTensor = tmpBufferWork_.Get<float>();
        AscendC::LocalTensor<float> accTensor = tmpBufferAcc_.Get<float>();
#endif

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
        // dot product of the one tile of X and W 
        Mul(wTmpTensor, xTmpTensor, wTmpTensor, numElements);
        AscendC::PipeBarrier<PIPE_V>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        // dst/src/shared-tmp must be three distinct buffers: on arch 200
        // (310P) ReduceSum accumulates as a tree per repeat and keeps
        // intermediates in the shared buffer, so aliasing src corrupts it.
        ReduceSum<float>(accTensor, wTmpTensor, workTensor, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        // The scalar unit must not read the result before the vector unit has
        // produced it.
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
        acc += accTensor.GetValue(0);
#else
        ReduceSum<float>(wTmpTensor, wTmpTensor, wTmpTensor, numElements);
        AscendC::PipeBarrier<PIPE_V>();
        acc += wTmpTensor.GetValue(0);
#endif
    }

    template <bool INCREMENTAL_MODE>
    __aicore__ inline void CopyAndComputeLastIteration(const int64_t idx, int32_t rowIdx, float &acc)
    {
        int32_t colIdx = inputHiddenDim_ / TILE_LENGTH;
        int32_t remaining = inputHiddenDim_ % TILE_LENGTH;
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

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        // outBufferY_ is filled by SetValue (scalar); order it before Muls.
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
#endif
        Muls(yOutLocal, yLocal, scale_, maxLoRARank_);
        AscendC::PipeBarrier<PIPE_V>();

        outQueueY_.EnQue<Y_T>(yOutLocal);
    }

    __aicore__ inline void CopyOut(const int64_t idx)
    {
        AscendC::LocalTensor<Y_T> yOutLocal = outQueueY_.DeQue<Y_T>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        // Plain DataCopy is used on Atlas 310P, where DataCopyPad is not
        // supported and this store is the only way the LoRA delta reaches GM.
        uint16_t blockLen = static_cast<uint16_t>(maxLoRARank_ * sizeof(Y_T) / 32);
        DataCopy(yOutGm_[maxLoRARank_ * idx], yOutLocal, {1, blockLen, 0, 0});
#else
        uint16_t blockLen = static_cast<uint16_t>(maxLoRARank_ * sizeof(Y_T));
        DataCopyPad(yOutGm_[maxLoRARank_ * idx], yOutLocal, {1, blockLen, 0, 0});
#endif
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
    float scale_;
    uint32_t singleLoRAWeightLen_;
    int64_t reqLoRAIndex_;
    uint64_t reqLoRAWeightOffset_;
    bool incremental_;
};

#define SGMV_SHRINK_TYPE_DECLARE(TYPE)                                                                                 \
    extern "C" __global__ __aicore__ void sgmv_shrink_##TYPE(__gm__ void* x, __gm__ void* weight,                      \
                                                             __gm__ void* loraIndices, uint32_t loraIndicesSize,       \
                                                             __gm__ void* seqLen, uint32_t seqLenSize,                 \
                                                             __gm__ void* y, uint32_t batchSize,                       \
                                                             uint32_t numTokensPerCore, uint32_t inputHiddenDim,       \
                                                             uint32_t maxLoRARank, float scale)                        \
    {                                                                                                                  \
        AscendC::TPipe pipe;                                                                                           \
        SGMVShrink<TYPE> op(&pipe);                                                                                    \
        op.Init(x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize,                                           \
            y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank, scale);                                       \
        op.Process();                                                                                                  \
    }

// declare all dtype kernel
SGMV_SHRINK_TYPE_DECLARE(half)
#if defined(ASCEND_PLATFORM_310P)
    // skip bf16 on 310P
#elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    SGMV_SHRINK_TYPE_DECLARE(bfloat16_t)
#endif

namespace vllm_ascend {
extern void sgmv_shrink_impl(AscendType type, void* stream, void* x, void* weight, 
                             void* loraIndices, uint32_t loraIndicesSize,
                             void* seqLen, uint32_t seqLenSize,
                             void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim,
                             uint32_t maxLoRARank, float scale)
{
    uint32_t blockDim = (batchSize + numTokensPerCore - 1) / numTokensPerCore;
    if (type == AscendType::FP16) {
        sgmv_shrink_half<<<blockDim, nullptr, stream>>>(x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, 
                                                        y, batchSize, 
                                                        numTokensPerCore, inputHiddenDim, maxLoRARank,
                                                        scale);
    } else if (type == AscendType::BF16) {
        #if defined(ASCEND_PLATFORM_310P)
        // skip bf16 on 310P
        #elif !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
        sgmv_shrink_bfloat16_t<<<blockDim, nullptr, stream>>>(x, weight, loraIndices, loraIndicesSize, 
                                                                  seqLen, seqLenSize, 
                                                                  y, batchSize,
                                                                  numTokensPerCore, inputHiddenDim, maxLoRARank,
                                                                  scale);
        #endif
    } else {
        return;
    }
}

} // namespace vllm_ascend