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

// Fused gate_up projection + SwiGLU for BF16 Llama-style single-token decode.
// Inputs: x [1, hidden], weight [2 * intermediate, hidden].
// Output: out [1, intermediate].

#include "kernel_operator.h"
#include "types.h"

namespace {
constexpr uint32_t kMaxHidden = 2048;
constexpr uint32_t kMaxPairsPerBlock = 192;
constexpr uint32_t kTileRows = 8;
constexpr uint32_t kBufferNum = 1;
constexpr uint32_t kVectorCores = 40;
constexpr uint32_t kBlockBytes = 32;
constexpr uint32_t kFloatPerBlock = kBlockBytes / sizeof(float);
constexpr uint32_t kBf16PerBlock = kBlockBytes / sizeof(bfloat16_t);
}  // namespace


class KernelGateUpSwiglu {
public:
    __aicore__ inline KernelGateUpSwiglu(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR out,
        uint32_t hidden, uint32_t intermediate)
    {
        hidden_ = hidden;
        intermediate_ = intermediate;
        xGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        wGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
        outGm_.SetGlobalBuffer((__gm__ bfloat16_t*)out);

        pipe_->InitBuffer(inQueueX_, 1, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(inQueueW_, kBufferNum, kTileRows * kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(tmpBufferX_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, kTileRows * kMaxHidden * sizeof(float));
        pipe_->InitBuffer(reduceWorkBuffer_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(reduceDstBuffer_, kTileRows * kFloatPerBlock * sizeof(float));
        pipe_->InitBuffer(gateBuffer_, kMaxPairsPerBlock * sizeof(float));
        pipe_->InitBuffer(upBuffer_, kMaxPairsPerBlock * sizeof(float));
        pipe_->InitBuffer(tensorBuffer_, kMaxPairsPerBlock * sizeof(float));
        pipe_->InitBuffer(gateBf16Buffer_, kMaxPairsPerBlock * sizeof(bfloat16_t));
        pipe_->InitBuffer(upBf16Buffer_, kMaxPairsPerBlock * sizeof(bfloat16_t));
        pipe_->InitBuffer(outQueue_, 1, kMaxPairsPerBlock * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();

        AscendC::LocalTensor<float> xFp32 = tmpBufferX_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> xLocal = inQueueX_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xLocal, xGm_, hidden_);
        inQueueX_.EnQue(xLocal);
        AscendC::LocalTensor<bfloat16_t> xDeq = inQueueX_.DeQue<bfloat16_t>();
        AscendC::Cast(xFp32, xDeq, AscendC::RoundMode::CAST_NONE, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueX_.FreeTensor(xDeq);

        int64_t pairsPerBlock = (static_cast<int64_t>(intermediate_) + blockNum - 1) / blockNum;
        pairsPerBlock = (pairsPerBlock + kBf16PerBlock - 1) / kBf16PerBlock * kBf16PerBlock;
        int64_t startPair = blockIdx * pairsPerBlock;
        int64_t endPair = startPair + pairsPerBlock;
        if (endPair > static_cast<int64_t>(intermediate_)) {
            endPair = static_cast<int64_t>(intermediate_);
        }
        if (startPair >= endPair) {
            return;
        }
        uint32_t pairs = static_cast<uint32_t>(endPair - startPair);
        AscendC::LocalTensor<float> gateLocal = gateBuffer_.Get<float>();
        AscendC::LocalTensor<float> upLocal = upBuffer_.Get<float>();

        for (uint32_t j = 0; j < pairs; j += kTileRows) {
            uint32_t count = (pairs - j < kTileRows) ? (pairs - j) : kTileRows;
            int64_t gateRow = startPair + (int64_t)j;
            ComputeRows(gateRow, count, gateLocal, j, xFp32);
            ComputeRows((int64_t)intermediate_ + gateRow, count, upLocal, j, xFp32);
        }

        AscendC::LocalTensor<float> tmp = tensorBuffer_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> gateBf16 = gateBf16Buffer_.Get<bfloat16_t>();
        AscendC::LocalTensor<bfloat16_t> upBf16 = upBf16Buffer_.Get<bfloat16_t>();

        // Match unfused path: matmul output and SwiGLU inputs are bf16.
        uint32_t pairsAlign = (pairs + kBf16PerBlock - 1) / kBf16PerBlock * kBf16PerBlock;
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();
        AscendC::Cast(gateBf16, gateLocal, AscendC::RoundMode::CAST_RINT, pairsAlign);
        AscendC::Cast(upBf16, upLocal, AscendC::RoundMode::CAST_RINT, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(gateLocal, gateBf16, AscendC::RoundMode::CAST_NONE, pairsAlign);
        AscendC::Cast(upLocal, upBf16, AscendC::RoundMode::CAST_NONE, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();

        // silu(gate) * up = gate / (1 + exp(-gate)) * up
        AscendC::Muls(tmp, gateLocal, -1.0f, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmp, tmp, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmp, tmp, 1.0f, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(tmp, gateLocal, tmp, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmp, tmp, upLocal, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<bfloat16_t> outLocal = outQueue_.AllocTensor<bfloat16_t>();
        AscendC::Cast(outLocal, tmp, AscendC::RoundMode::CAST_RINT, pairsAlign);
        AscendC::PipeBarrier<PIPE_V>();
        outQueue_.EnQue(outLocal);
        AscendC::LocalTensor<bfloat16_t> outDeq = outQueue_.DeQue<bfloat16_t>();
        uint16_t blockLen = static_cast<uint16_t>(pairs * sizeof(bfloat16_t));
        AscendC::DataCopyPad(outGm_[startPair], outDeq, {1, blockLen, 0, 0});
        outQueue_.FreeTensor(outDeq);
    }

    __aicore__ inline void ComputeRows(
        int64_t rowStart, uint32_t count,
        AscendC::LocalTensor<float>& dstVec, uint32_t dstOffset,
        const AscendC::LocalTensor<float>& xFp32)
    {
        AscendC::LocalTensor<float> wTmp = tmpBufferW_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> wLocal = inQueueW_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(wLocal, wGm_[rowStart * (int64_t)hidden_], count * hidden_);
        inQueueW_.EnQue(wLocal);
        AscendC::LocalTensor<bfloat16_t> wDeq = inQueueW_.DeQue<bfloat16_t>();
        AscendC::Cast(wTmp, wDeq, AscendC::RoundMode::CAST_NONE, count * hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueW_.FreeTensor(wDeq);
        for (uint32_t r = 0; r < count; ++r) {
            AscendC::LocalTensor<float> row = wTmp[r * hidden_];
            AscendC::Mul(row, xFp32, row, hidden_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<float> reduceWork = reduceWorkBuffer_.Get<float>();
        AscendC::LocalTensor<float> reduceDst = reduceDstBuffer_.Get<float>();
        for (uint32_t r = 0; r < count; ++r) {
            AscendC::LocalTensor<float> row = wTmp[r * hidden_];
            AscendC::LocalTensor<float> dst = reduceDst[r * kFloatPerBlock];
            AscendC::ReduceSum<float>(dst, row, reduceWork, hidden_);
        }
        AscendC::PipeBarrier<PIPE_V>();
        vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
        for (uint32_t r = 0; r < count; ++r) {
            dstVec.SetValue(dstOffset + r, reduceDst.GetValue(r * kFloatPerBlock));
        }
    }

private:
    AscendC::TPipe* pipe_;
    uint32_t hidden_ = 0;
    uint32_t intermediate_ = 0;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> inQueueW_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferX_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferW_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceWorkBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceDstBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> upBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tensorBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateBf16Buffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> upBf16Buffer_;
    AscendC::GlobalTensor<bfloat16_t> xGm_;
    AscendC::GlobalTensor<bfloat16_t> wGm_;
    AscendC::GlobalTensor<bfloat16_t> outGm_;
};


#if !defined(ASCEND_PLATFORM_310P)
extern "C" __global__ __aicore__ void gate_up_swiglu_bfloat16(
    GM_ADDR x, GM_ADDR weight, GM_ADDR out,
    uint32_t hidden, uint32_t intermediate)
{
    AscendC::TPipe pipe;
    KernelGateUpSwiglu op(&pipe);
    op.Init(x, weight, out, hidden, intermediate);
    op.Process();
}
#endif

namespace vllm_ascend {
extern void gate_up_swiglu_impl(
    void* stream, void* x, void* weight, void* out,
    uint32_t hidden, uint32_t intermediate)
{
#if !defined(ASCEND_PLATFORM_310P)
    uint32_t blockDim = intermediate < kVectorCores ? intermediate : kVectorCores;
    gate_up_swiglu_bfloat16<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(out),
        hidden, intermediate);
#endif
}
}  // namespace vllm_ascend
