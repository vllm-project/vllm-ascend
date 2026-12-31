/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 *
 * AscendC AIV kernel for Qwen4Exp HyperConnection prefill residual combine +
 * per-stream Gemma RMSNorm. Supports hidden sizes divisible by 64 up to 4096
 * (including Qwen4 H=2048 and Qwen3.8 H=2560) in a single HBM pass with
 * UB-resident gamma and 2-stage double-buffered MTE2/V/MTE3 pipelining.
 */

#include "kernel_operator.h"
#include "types.h"

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

class HCPrefillCombineNormBF16 {
public:
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t INJ_CHUNK_ROWS = 64;

    __aicore__ inline HCPrefillCombineNormBF16(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        __gm__ void* residual,
        __gm__ void* blockOut,
        __gm__ void* injection,
        __gm__ void* gamma,
        __gm__ void* combined,
        __gm__ void* normalized,
        uint32_t rows,
        uint32_t streams,
        uint32_t hidden,
        float eps)
    {
        rows_ = rows;
        streams_ = streams;
        hidden_ = hidden;
        width_ = streams * hidden;
        eps_ = eps;
        invHidden_ = 1.0f / static_cast<float>(hidden);

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t baseRows = rows / coreNum;
        uint32_t remRows = rows % coreNum;
        rowStart_ = coreIdx * baseRows + (coreIdx < remRows ? coreIdx : remRows);
        rowCount_ = baseRows + (coreIdx < remRows ? 1 : 0);

        residualGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(residual), static_cast<uint64_t>(rows) * width_);
        blockGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(blockOut), static_cast<uint64_t>(rows) * hidden_);
        injGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(injection), static_cast<uint64_t>(rows) * streams_);
        gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma), width_);
        combinedGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(combined), static_cast<uint64_t>(rows) * width_);
        normGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(normalized), static_cast<uint64_t>(rows) * width_);

        uint32_t hBytesBf16 = hidden_ * sizeof(bfloat16_t);
        uint32_t hBytesF32 = hidden_ * sizeof(float);
        uint32_t injChunkElems = ((INJ_CHUNK_ROWS * streams_ + 15) / 16) * 16;

        // Resident UB buffers; host validates total UB usage against hardware limit.
        pipe_->InitBuffer(gammaBuf_, width_ * sizeof(float));
        pipe_->InitBuffer(injBf16Buf_, injChunkElems * sizeof(bfloat16_t));
        pipe_->InitBuffer(injF32Buf_, injChunkElems * sizeof(float));
        pipe_->InitBuffer(blockBf16Buf_, hBytesBf16);
        pipe_->InitBuffer(blockF32Buf_, hBytesF32);
        pipe_->InitBuffer(tmpF32Buf_, hBytesF32);
        pipe_->InitBuffer(sqF32Buf_, hBytesF32);
        // ReduceSum FP32 workspace needs ceil(hidden / 64) * 32 bytes; for hidden <= 4096
        // the upper bound is 2048 bytes, so allocating 2048 bytes covers all valid widths.
        pipe_->InitBuffer(redOutBuf_, 64);
        pipe_->InitBuffer(redWorkBuf_, 2048);

        // 2-stage double-buffered queues for streaming residual -> combined + norm.
        pipe_->InitBuffer(resInQ_, BUFFER_NUM, hBytesBf16);
        pipe_->InitBuffer(combOutQ_, BUFFER_NUM, hBytesBf16);
        pipe_->InitBuffer(normOutQ_, BUFFER_NUM, hBytesBf16);
    }

    __aicore__ inline void Process()
    {
        if (rowCount_ == 0) {
            return;
        }

        AscendC::LocalTensor<float> gammaLocal = gammaBuf_.Get<float>();
        AscendC::DataCopy(gammaLocal, gammaGm_, width_);
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_V>();
        AscendC::Adds(gammaLocal, gammaLocal, 1.0f, width_);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<bfloat16_t> injBf16 = injBf16Buf_.Get<bfloat16_t>();
        AscendC::LocalTensor<float> injF32 = injF32Buf_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> blockBf16 = blockBf16Buf_.Get<bfloat16_t>();
        AscendC::LocalTensor<float> blockF32 = blockF32Buf_.Get<float>();
        AscendC::LocalTensor<float> tmpF32 = tmpF32Buf_.Get<float>();
        AscendC::LocalTensor<float> sqF32 = sqF32Buf_.Get<float>();
        AscendC::LocalTensor<float> redOut = redOutBuf_.Get<float>();
        AscendC::LocalTensor<float> redWork = redWorkBuf_.Get<float>();

        for (uint32_t chunkOff = 0; chunkOff < rowCount_; chunkOff += INJ_CHUNK_ROWS) {
            uint32_t curChunk = rowCount_ - chunkOff;
            if (curChunk > INJ_CHUNK_ROWS) {
                curChunk = INJ_CHUNK_ROWS;
            }
            uint32_t actualInjElems = curChunk * streams_;
            uint32_t alignedInjElems = ((actualInjElems + 15) / 16) * 16;
            uint8_t rightPad = static_cast<uint8_t>(alignedInjElems - actualInjElems);
            uint32_t injBytes = actualInjElems * sizeof(bfloat16_t);
            uint64_t chunkRowStart = static_cast<uint64_t>(rowStart_ + chunkOff);

            // Use DataCopyPad to read exact bytes without out-of-bounds GM reads on tail chunks.
            AscendC::DataCopyExtParams copyParams{1, injBytes, 0, 0, 0};
            AscendC::DataCopyPadExtParams<bfloat16_t> padParams{true, 0, rightPad, static_cast<bfloat16_t>(0)};
            AscendC::DataCopyPad(injBf16, injGm_[chunkRowStart * streams_], copyParams, padParams);
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_V>();
            AscendC::Cast(injF32, injBf16, AscendC::RoundMode::CAST_NONE, alignedInjElems);
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();

            for (uint32_t lr = 0; lr < curChunk; ++lr) {
                uint64_t row = chunkRowStart + lr;
                uint64_t rowWidthOff = row * width_;

                // Load block[row] once and reuse across all streams.
                AscendC::DataCopy(blockBf16, blockGm_[row * hidden_], hidden_);
                {
                    AscendC::LocalTensor<bfloat16_t> res0 = resInQ_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(res0, residualGm_[rowWidthOff], hidden_);
                    resInQ_.EnQue(res0);
                }
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::MTE2_V>();
                AscendC::Cast(blockF32, blockBf16, AscendC::RoundMode::CAST_NONE, hidden_);
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_MTE2>();
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t s = 0; s < streams_; ++s) {
                    if (s + 1 < streams_) {
                        AscendC::LocalTensor<bfloat16_t> resNext = resInQ_.AllocTensor<bfloat16_t>();
                        AscendC::DataCopy(resNext, residualGm_[rowWidthOff + (s + 1) * hidden_], hidden_);
                        resInQ_.EnQue(resNext);
                    }

                    float w = injF32.GetValue(lr * streams_ + s);
                    AscendC::LocalTensor<bfloat16_t> resBf16 = resInQ_.DeQue<bfloat16_t>();
                    AscendC::Cast(tmpF32, resBf16, AscendC::RoundMode::CAST_NONE, hidden_);
                    resInQ_.FreeTensor(resBf16);
                    AscendC::PipeBarrier<PIPE_V>();

                    // tmpF32 = residual + w * block
                    AscendC::Axpy(tmpF32, blockF32, w, hidden_);
                    AscendC::PipeBarrier<PIPE_V>();

                    // Round to BF16 for combined output and re-cast to FP32 before RMSNorm.
                    AscendC::LocalTensor<bfloat16_t> combBf16 = combOutQ_.AllocTensor<bfloat16_t>();
                    AscendC::Cast(combBf16, tmpF32, AscendC::RoundMode::CAST_RINT, hidden_);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(tmpF32, combBf16, AscendC::RoundMode::CAST_NONE, hidden_);
                    combOutQ_.EnQue(combBf16);

                    {
                        AscendC::LocalTensor<bfloat16_t> cOut = combOutQ_.DeQue<bfloat16_t>();
                        AscendC::DataCopy(combinedGm_[rowWidthOff + s * hidden_], cOut, hidden_);
                        combOutQ_.FreeTensor(cOut);
                    }

                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(sqF32, tmpF32, tmpF32, hidden_);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::ReduceSum<float>(redOut, sqF32, redWork, hidden_);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(redOut, redOut, invHidden_, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(redOut, redOut, eps_, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Rsqrt(redOut, redOut, 8);
                    vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
                    float invRms = redOut.GetValue(0);

                    AscendC::Muls(tmpF32, tmpF32, invRms, hidden_);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpF32, tmpF32, gammaLocal[s * hidden_], hidden_);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::LocalTensor<bfloat16_t> normBf16 = normOutQ_.AllocTensor<bfloat16_t>();
                    AscendC::Cast(normBf16, tmpF32, AscendC::RoundMode::CAST_RINT, hidden_);
                    normOutQ_.EnQue(normBf16);

                    {
                        AscendC::LocalTensor<bfloat16_t> nOut = normOutQ_.DeQue<bfloat16_t>();
                        AscendC::DataCopy(normGm_[rowWidthOff + s * hidden_], nOut, hidden_);
                        normOutQ_.FreeTensor(nOut);
                    }
                }
            }
        }
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::GlobalTensor<bfloat16_t> residualGm_;
    AscendC::GlobalTensor<bfloat16_t> blockGm_;
    AscendC::GlobalTensor<bfloat16_t> injGm_;
    AscendC::GlobalTensor<float> gammaGm_;
    AscendC::GlobalTensor<bfloat16_t> combinedGm_;
    AscendC::GlobalTensor<bfloat16_t> normGm_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> gammaBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> injBf16Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> injF32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> blockBf16Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> blockF32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sqF32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redOutBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redWorkBuf_;

    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> resInQ_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> combOutQ_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> normOutQ_;

    uint32_t rows_{0};
    uint32_t streams_{0};
    uint32_t hidden_{0};
    uint32_t width_{0};
    uint32_t rowStart_{0};
    uint32_t rowCount_{0};
    float eps_{1e-6f};
    float invHidden_{0.0f};
};

extern "C" __global__ __aicore__ void hc_prefill_combine_norm_bf16_kernel(
    __gm__ void* residual,
    __gm__ void* blockOut,
    __gm__ void* injection,
    __gm__ void* gamma,
    __gm__ void* combined,
    __gm__ void* normalized,
    uint32_t rows,
    uint32_t streams,
    uint32_t hidden,
    float eps)
{
    AscendC::TPipe pipe;
    HCPrefillCombineNormBF16 op(&pipe);
    op.Init(residual, blockOut, injection, gamma, combined, normalized, rows, streams, hidden, eps);
    op.Process();
}

#endif

namespace vllm_ascend {

void hc_prefill_combine_norm_bf16_impl(
    void* stream,
    uint32_t blockDim,
    void* residual,
    void* blockOut,
    void* injection,
    void* gamma,
    void* combined,
    void* normalized,
    uint32_t rows,
    uint32_t streams,
    uint32_t hidden,
    float eps)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    hc_prefill_combine_norm_bf16_kernel<<<blockDim, nullptr, stream>>>(
        residual, blockOut, injection, gamma, combined, normalized, rows, streams, hidden, eps);
#endif
}

} // namespace vllm_ascend
