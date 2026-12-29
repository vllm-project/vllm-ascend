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

// Fused QKV projection + RoPE for BF16 Llama-style single-token decode (T=1).
// Weight layout: [ (num_q_heads + 2 * num_kv_heads) * 128, hidden_size ].
// Outputs: q [1, num_q_heads * 128], k [1, num_kv_heads * 128],
//          v [1, num_kv_heads * 128].

#include "kernel_operator.h"
#include "types.h"

namespace {
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kMaxHidden = 4096;
constexpr uint32_t kBufferNum = 2;
}  // namespace

class KernelQkvRope {
public:
    __aicore__ inline explicit KernelQkvRope(AscendC::TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR cos, GM_ADDR sin,
        GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out,
        uint32_t hidden, uint32_t q_heads, uint32_t kv_heads)
    {
        hidden_ = hidden;
        q_heads_ = q_heads;
        kv_heads_ = kv_heads;
        total_heads_ = q_heads + 2 * kv_heads;

        xGm_.SetGlobalBuffer((__gm__ bfloat16_t*)x);
        wGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weight);
        cosGm_.SetGlobalBuffer((__gm__ bfloat16_t*)cos);
        sinGm_.SetGlobalBuffer((__gm__ bfloat16_t*)sin);
        qGm_.SetGlobalBuffer((__gm__ bfloat16_t*)q_out);
        kGm_.SetGlobalBuffer((__gm__ bfloat16_t*)k_out);
        vGm_.SetGlobalBuffer((__gm__ bfloat16_t*)v_out);

        pipe_->InitBuffer(inQueueX_, 1, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(inQueueW_, kBufferNum, kMaxHidden * sizeof(bfloat16_t));
        pipe_->InitBuffer(cosQueue_, 1, kHeadDim * sizeof(bfloat16_t));
        pipe_->InitBuffer(sinQueue_, 1, kHeadDim * sizeof(bfloat16_t));
        pipe_->InitBuffer(tmpBufferX_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(tmpBufferW_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(reduceWorkBuffer_, kMaxHidden * sizeof(float));
        pipe_->InitBuffer(cosBuffer_, kHeadDim * sizeof(float));
        pipe_->InitBuffer(sinBuffer_, kHeadDim * sizeof(float));
        pipe_->InitBuffer(yBuffer_, kHeadDim * sizeof(float));
        pipe_->InitBuffer(reduceDstBuffer_, 8 * sizeof(float));
        pipe_->InitBuffer(outQueue_, 1, kHeadDim * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        CopyInInputs();

        for (int64_t head = blockIdx; head < (int64_t)total_heads_; head += blockNum) {
            int64_t rowBase = head * (int64_t)kHeadDim;
            AscendC::LocalTensor<float> yLocal = yBuffer_.Get<float>();
            AscendC::LocalTensor<float> xFp32 = tmpBufferX_.Get<float>();
            AscendC::LocalTensor<float> wFp32 = tmpBufferW_.Get<float>();
            AscendC::LocalTensor<float> reduceWork = reduceWorkBuffer_.Get<float>();
            AscendC::LocalTensor<float> reduceDst = reduceDstBuffer_.Get<float>();

            AscendC::LocalTensor<bfloat16_t> wLocal = inQueueW_.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(wLocal, wGm_[rowBase * (int64_t)hidden_], hidden_);
            inQueueW_.EnQue(wLocal);

            for (uint32_t r = 0; r < kHeadDim; ++r) {
                if (r + 1 < kHeadDim) {
                    AscendC::LocalTensor<bfloat16_t> wNext = inQueueW_.AllocTensor<bfloat16_t>();
                    AscendC::DataCopy(
                        wNext, wGm_[(rowBase + (int64_t)r + 1) * (int64_t)hidden_], hidden_);
                    inQueueW_.EnQue(wNext);
                }
                AscendC::LocalTensor<bfloat16_t> wDeq = inQueueW_.DeQue<bfloat16_t>();
                AscendC::Cast(wFp32, wDeq, AscendC::RoundMode::CAST_NONE, hidden_);
                AscendC::PipeBarrier<PIPE_V>();
                inQueueW_.FreeTensor(wDeq);

                AscendC::Mul(wFp32, xFp32, wFp32, hidden_);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(reduceDst, wFp32, reduceWork, hidden_);
                AscendC::PipeBarrier<PIPE_V>();
                vllm_ascend::SetWaitFlag<AscendC::HardEvent::V_S>();
                yLocal.SetValue(r, reduceDst.GetValue(0));
            }
            vllm_ascend::SetWaitFlag<AscendC::HardEvent::S_V>();

            bool isQ = head < (int64_t)q_heads_;
            bool isK = head >= (int64_t)q_heads_ && head < (int64_t)(q_heads_ + kv_heads_);
            AscendC::LocalTensor<bfloat16_t> outLocal = outQueue_.AllocTensor<bfloat16_t>();

            // Match the unfused path: each linear output is rounded to bf16
            // before RoPE is applied.
            AscendC::Cast(outLocal, yLocal, AscendC::RoundMode::CAST_RINT, kHeadDim);
            AscendC::PipeBarrier<PIPE_V>();
            if (isQ || isK) {
                AscendC::Cast(yLocal, outLocal, AscendC::RoundMode::CAST_NONE, kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::LocalTensor<float> cosLocal = cosBuffer_.Get<float>();
                AscendC::LocalTensor<float> sinLocal = sinBuffer_.Get<float>();
                constexpr uint32_t kHalf = kHeadDim / 2;
                AscendC::LocalTensor<float> yFirst = yLocal[0];
                AscendC::LocalTensor<float> ySecond = yLocal[kHalf];
                AscendC::LocalTensor<float> cosFirst = cosLocal[0];
                AscendC::LocalTensor<float> cosSecond = cosLocal[kHalf];
                AscendC::LocalTensor<float> sinFirst = sinLocal[0];
                AscendC::LocalTensor<float> sinSecond = sinLocal[kHalf];
                AscendC::LocalTensor<float> tmpW = tmpBufferW_.Get<float>();
                AscendC::LocalTensor<float> t0 = tmpW[0];
                AscendC::LocalTensor<float> t1 = tmpW[kHalf];
                AscendC::LocalTensor<float> t2 = tmpW[kHalf * 2];
                AscendC::LocalTensor<float> t3 = tmpW[kHalf * 3];

                AscendC::Mul(t0, yFirst, cosFirst, kHalf);
                AscendC::Mul(t1, ySecond, sinFirst, kHalf);
                AscendC::Mul(t2, ySecond, cosSecond, kHalf);
                AscendC::Mul(t3, yFirst, sinSecond, kHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(yFirst, t0, t1, kHalf);
                AscendC::Add(ySecond, t2, t3, kHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outLocal, yLocal, AscendC::RoundMode::CAST_RINT, kHeadDim);
                AscendC::PipeBarrier<PIPE_V>();
            }
            outQueue_.EnQue(outLocal);
            AscendC::LocalTensor<bfloat16_t> outDeq = outQueue_.DeQue<bfloat16_t>();
            if (isQ) {
                AscendC::DataCopy(qGm_[head * (int64_t)kHeadDim], outDeq, kHeadDim);
            } else if (isK) {
                AscendC::DataCopy(kGm_[(head - (int64_t)q_heads_) * (int64_t)kHeadDim], outDeq, kHeadDim);
            } else {
                AscendC::DataCopy(
                    vGm_[(head - (int64_t)q_heads_ - (int64_t)kv_heads_) * (int64_t)kHeadDim],
                    outDeq,
                    kHeadDim);
            }
            outQueue_.FreeTensor(outDeq);
        }
    }

private:
    __aicore__ inline void CopyInInputs()
    {
        AscendC::LocalTensor<bfloat16_t> xLocal = inQueueX_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(xLocal, xGm_, hidden_);
        inQueueX_.EnQue(xLocal);
        AscendC::LocalTensor<float> xFp32 = tmpBufferX_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> xDeq = inQueueX_.DeQue<bfloat16_t>();
        AscendC::Cast(xFp32, xDeq, AscendC::RoundMode::CAST_NONE, hidden_);
        AscendC::PipeBarrier<PIPE_V>();
        inQueueX_.FreeTensor(xDeq);

        AscendC::LocalTensor<bfloat16_t> cosBf16 = cosQueue_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(cosBf16, cosGm_, kHeadDim);
        cosQueue_.EnQue(cosBf16);
        AscendC::LocalTensor<float> cosFp32 = cosBuffer_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> cosDeq = cosQueue_.DeQue<bfloat16_t>();
        AscendC::Cast(cosFp32, cosDeq, AscendC::RoundMode::CAST_NONE, kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
        cosQueue_.FreeTensor(cosDeq);

        AscendC::LocalTensor<bfloat16_t> sinBf16 = sinQueue_.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(sinBf16, sinGm_, kHeadDim);
        sinQueue_.EnQue(sinBf16);
        AscendC::LocalTensor<float> sinFp32 = sinBuffer_.Get<float>();
        AscendC::LocalTensor<bfloat16_t> sinDeq = sinQueue_.DeQue<bfloat16_t>();
        AscendC::Cast(sinFp32, sinDeq, AscendC::RoundMode::CAST_NONE, kHeadDim);
        AscendC::PipeBarrier<PIPE_V>();
        sinQueue_.FreeTensor(sinDeq);
    }

private:
    AscendC::TPipe* pipe_;
    uint32_t hidden_ = 0;
    uint32_t q_heads_ = 0;
    uint32_t kv_heads_ = 0;
    uint32_t total_heads_ = 0;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> inQueueW_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> cosQueue_;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> sinQueue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferX_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBufferW_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceWorkBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cosBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sinBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> yBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceDstBuffer_;
    AscendC::GlobalTensor<bfloat16_t> xGm_;
    AscendC::GlobalTensor<bfloat16_t> wGm_;
    AscendC::GlobalTensor<bfloat16_t> cosGm_;
    AscendC::GlobalTensor<bfloat16_t> sinGm_;
    AscendC::GlobalTensor<bfloat16_t> qGm_;
    AscendC::GlobalTensor<bfloat16_t> kGm_;
    AscendC::GlobalTensor<bfloat16_t> vGm_;
};

#if !defined(ASCEND_PLATFORM_310P)
extern "C" __global__ __aicore__ void qkv_rope_bfloat16(
    GM_ADDR x, GM_ADDR weight, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out,
    uint32_t hidden, uint32_t q_heads, uint32_t kv_heads)
{
    AscendC::TPipe pipe;
    KernelQkvRope op(&pipe);
    op.Init(x, weight, cos, sin, q_out, k_out, v_out, hidden, q_heads, kv_heads);
    op.Process();
}
#endif

namespace vllm_ascend {
extern void qkv_rope_impl(
    void* stream, void* x, void* weight, void* cos, void* sin,
    void* q_out, void* k_out, void* v_out,
    uint32_t hidden, uint32_t q_heads, uint32_t kv_heads)
{
#if !defined(ASCEND_PLATFORM_310P)
    uint32_t blockDim = q_heads + 2 * kv_heads;
    qkv_rope_bfloat16<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x),
        reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(cos),
        reinterpret_cast<uint8_t*>(sin),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_out),
        reinterpret_cast<uint8_t*>(v_out),
        hidden, q_heads, kv_heads);
#endif
}
}  // namespace vllm_ascend
