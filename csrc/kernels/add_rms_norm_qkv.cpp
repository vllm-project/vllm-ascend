/*
 * Copyright (c) 2026 youlituao. All rights reserved.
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

// Fused AddRMSNorm + QKV projection for BF16 Llama-style single-token decode.
// Inputs: x [1, hidden], residual [1, hidden], gamma [hidden],
//         weight [total_out, hidden], eps.
// Outputs: residual_out [1, hidden], qkv_out [1, total_out].

// PoC AscendC kernel: fused AddRMSNorm + QKV GEMV for Llama-style decode (T=1).
// Copyright (c) 2026 youlituao
//
// Licensed under the BSD 3-Clause License.


#include "kernel_operator.h"
#include "types.h"

namespace {
constexpr uint32_t kMaxHidden = 2048;
constexpr uint32_t kMaxRowsPerBlock = 128;
constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kVectorCores = 40;
}  // namespace


class KernelAddRmsNormQkv {
public:
    __aicore__ inline KernelAddRmsNormQkv(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR residual, GM_ADDR gamma, GM_ADDR weight,
        GM_ADDR residual_out, GM_ADDR qkv_out,
        uint32_t hidden, uint32_t total_out, float eps)
    {
        hidden_ = hidden;
        total_out_ = total_out;
        eps_ = eps;

        xGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        resGm_.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
        gammaGm_.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
        wGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
        resOutGm_.SetGlobalBuffer((__gm__ bfloat16_t*)residual_out);
        qkvOutGm_.SetGlobalBuffer((__gm__ bfloat16_t*)qkv_out);

        pipe_->InitBuffer(inQueueX_, 1, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(inQueueRes_, 1, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(inQueueGamma_, 1, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(inQueueW_, kBufferNum, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(tmpBufferX_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(tmpBufferRes_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(tmpBufferGamma_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(tmpBufferSq_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(reduceWorkBuffer_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(normBuffer_, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(resOutQueue_, 1, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(yBuffer_, kMaxRowsPerBlock * sizeof(float));
        pipe_->InitBuffer(outQueue_, 1, kMaxRowsPerBlock * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();

        AscendC::LocalTensor<float> xTmp = tmpBufferX_.Get<float>();
        AscendC::LocalTensor<float> resTmp = tmpBufferRes_.Get<float>();
        AscendC::LocalTensor<float> gammaTmp = tmpBufferGamma_.Get<float>();
        AscendC::LocalTensor<float> sqTmp = tmpBufferSq_.Get<float>();
        AscendC::LocalTensor<float> wTmp = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<float> reduceWork = reduceWorkBuffer_.Get<float>();

        // Load x, residual, gamma and cast to fp32.
        AscendC::LocalTensor<bfloat16_t> xLocal = inQueueX_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xLocal, xGm_, hidden_);
        inQueueX_.EnQue(xLocal);
        AscendC::LocalTensor<bfloat16_t> xDeq = inQueueX_.DeQue<bfloat16_t>();
        AscendC::Cast(xTmp, xDeq, AscendC::RoundMode::CAST_NONE, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueX_.FreeTensor(xDeq);

        AscendC::LocalTensor<bfloat16_t> resLocal = inQueueRes_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(resLocal, resGm_, hidden_);
        inQueueRes_.EnQue(resLocal);
        AscendC::LocalTensor<bfloat16_t> resDeq = inQueueRes_.DeQue<bfloat16_t>();
        AscendC::Cast(resTmp, resDeq, AscendC::RoundMode::CAST_NONE, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueRes_.FreeTensor(resDeq);

        AscendC::LocalTensor<bfloat16_t> gammaLocal = inQueueGamma_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(gammaLocal, gammaGm_, hidden_);
        inQueueGamma_.EnQue(gammaLocal);
        AscendC::LocalTensor<bfloat16_t> gammaDeq = inQueueGamma_.DeQue<bfloat16_t>();
        AscendC::Cast(gammaTmp, gammaDeq, AscendC::RoundMode::CAST_NONE, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueGamma_.FreeTensor(gammaDeq);

        // residual_out = x + residual
        AscendC::Add(resTmp, xTmp, resTmp, hidden_);
        AscendC::PipeBarrier<PIPE_V>();

        // Only block 0 writes residual_out.
        if (blockIdx == 0) {
            AscendC::LocalTensor<bfloat16_t> resOutLocal = resOutQueue_.AllocTensor<bfloat16_t>();
            AscendC::Cast(resOutLocal, resTmp, AscendC::RoundMode::CAST_RINT, hidden_);
            AscendC::PipeBarrier<PIPE_V>();
            resOutQueue_.EnQue(resOutLocal);
            AscendC::LocalTensor<bfloat16_t> resOutDeq = resOutQueue_.DeQue<bfloat16_t>();
            AscendC::DataCopy(resOutGm_, resOutDeq, hidden_);
            resOutQueue_.FreeTensor(resOutDeq);
        }

        // RMSNorm: normalized = residual_out * rsqrt(mean(residual_out^2) + eps) * gamma
        AscendC::Mul(sqTmp, resTmp, resTmp, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(wTmp, sqTmp, reduceWork, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
        float sum_sq = wTmp.GetValue(0);
        float mean_sq = sum_sq / static_cast<float>(hidden_) + eps_;
        // Scalar Newton-Raphson rsqrt (device libc does not provide sqrtf here).
        union {
            float f;
            uint32_t i;
        } converter;
        converter.f = mean_sq;
        converter.i = 0x5f3759dfu - (converter.i >> 1);
        float rstd = converter.f;
        rstd = rstd * (1.5f - 0.5f * mean_sq * rstd * rstd);
        rstd = rstd * (1.5f - 0.5f * mean_sq * rstd * rstd);
        rstd = rstd * (1.5f - 0.5f * mean_sq * rstd * rstd);
        rstd = rstd * (1.5f - 0.5f * mean_sq * rstd * rstd);
        AscendC::Muls(resTmp, resTmp, rstd, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(resTmp, resTmp, gammaTmp, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        // Match the unfused path: npu_add_rms_norm returns normalized bf16.
        AscendC::LocalTensor<bfloat16_t> normBf16 = normBuffer_.Get<bfloat16_t>();
        AscendC::Cast(normBf16, resTmp, AscendC::RoundMode::CAST_RINT, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(xTmp, normBf16, AscendC::RoundMode::CAST_NONE, hidden_);
        AscendC::PipeBarrier<PIPE_V>();

        // Distribute output rows across vector cores (16-row/32-byte aligned).
        int64_t rowsPerBlock = (static_cast<int64_t>(total_out_) + blockNum - 1) / blockNum;
        rowsPerBlock = (rowsPerBlock + 15) & ~static_cast<int64_t>(15);
        int64_t startRow = blockIdx * rowsPerBlock;
        int64_t endRow = startRow + rowsPerBlock;
        if (endRow > static_cast<int64_t>(total_out_)) {
            endRow = static_cast<int64_t>(total_out_);
        }
        if (startRow >= endRow) {
            return;
        }
        int64_t rows = endRow - startRow;
        AscendC::LocalTensor<float> yLocal = yBuffer_.Get<float>();

        // Double-buffer the weight rows so the next row's MTE2 overlaps compute.
        {
            AscendC::LocalTensor<bfloat16_t> wLocal = inQueueW_.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(wLocal, wGm_[startRow * static_cast<int64_t>(hidden_)], hidden_);
            inQueueW_.EnQue(wLocal);
        }
        for (int64_t r = 0; r < rows; ++r) {
            if (r + 1 < rows) {
                AscendC::LocalTensor<bfloat16_t> wNext = inQueueW_.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(wNext, wGm_[(startRow + r + 1) * static_cast<int64_t>(hidden_)], hidden_);
                inQueueW_.EnQue(wNext);
            }
            AscendC::LocalTensor<bfloat16_t> wDeq = inQueueW_.DeQue<bfloat16_t>();
            AscendC::Cast(wTmp, wDeq, AscendC::RoundMode::CAST_NONE, hidden_);
            AscendC::PipeBarrier<PIPE_V>();
            inQueueW_.FreeTensor(wDeq);
            AscendC::Mul(wTmp, xTmp, wTmp, hidden_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(sqTmp, wTmp, reduceWork, hidden_);
            AscendC::PipeBarrier<PIPE_V>();
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
            yLocal.SetValue(r, sqTmp.GetValue(0));
        }
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();

        AscendC::LocalTensor<bfloat16_t> outLocal = outQueue_.AllocTensor<bfloat16_t>();
        AscendC::Cast(outLocal, yLocal, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(rows));
        AscendC::PipeBarrier<PIPE_V>();
        outQueue_.EnQue(outLocal);
        AscendC::LocalTensor<bfloat16_t> outDeq = outQueue_.DeQue<bfloat16_t>();
        AscendC::DataCopy(qkvOutGm_[startRow], outDeq, static_cast<uint32_t>(rows));
        outQueue_.FreeTensor(outDeq);
    }

private:
    AscendC::TPipe* pipe_;
    uint32_t hidden_ = 0;
    uint32_t total_out_ = 0;
    float eps_ = 1e-6f;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueRes_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueGamma_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> inQueueW_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> resOutQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferX_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferRes_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferGamma_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferSq_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferW_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceWorkBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> normBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> yBuffer_;
    AscendC::GlobalTensor<bfloat16_t> xGm_;
    AscendC::GlobalTensor<bfloat16_t> resGm_;
    AscendC::GlobalTensor<bfloat16_t> gammaGm_;
    AscendC::GlobalTensor<bfloat16_t> wGm_;
    AscendC::GlobalTensor<bfloat16_t> resOutGm_;
    AscendC::GlobalTensor<bfloat16_t> qkvOutGm_;
};


#if !defined(ASCEND_PLATFORM_310P)
extern "C" __global__ __aicore__ void add_rms_norm_qkv_bfloat16(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gamma, GM_ADDR weight,
    GM_ADDR residual_out, GM_ADDR qkv_out,
    uint32_t hidden, uint32_t total_out, float eps)
{
    AscendC::TPipe pipe;
    KernelAddRmsNormQkv op(&pipe);
    op.Init(x, residual, gamma, weight, residual_out, qkv_out, hidden, total_out, eps);
    op.Process();
}
#endif

namespace vllm_ascend {
extern void add_rms_norm_qkv_impl(
    void* stream, void* x, void* residual, void* gamma, void* weight,
    void* residual_out, void* qkv_out,
    uint32_t hidden, uint32_t total_out, float eps)
{
#if !defined(ASCEND_PLATFORM_310P)
    uint32_t blockDim = total_out / 16;
    if (blockDim > kVectorCores) {
        blockDim = kVectorCores;
    }
    add_rms_norm_qkv_bfloat16<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(gamma),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(residual_out),
        reinterpret_cast<uint8_t*>(qkv_out),
        hidden, total_out, eps);
#endif
}
}  // namespace vllm_ascend
