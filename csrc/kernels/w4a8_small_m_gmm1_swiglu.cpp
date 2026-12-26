/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
#include <cstdint>

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

namespace {

using namespace AscendC;

constexpr uint32_t N_TILE = 64;
constexpr uint32_t N_TILE_BYTES = 32;
constexpr uint32_t BUF_NUM = 2;

class W4A8SmallMGmm1Swiglu {
public:
    static constexpr uint32_t K_DMA = 512;
    static constexpr uint32_t K_BLK = 256;

    __aicore__ inline W4A8SmallMGmm1Swiglu(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x_bf16,
        GM_ADDR w13_nz,
        GM_ADDR w13_scale_i64,
        GM_ADDR topk_ids,
        GM_ADDR out_f32,
        uint32_t T,
        uint32_t top_k,
        uint32_t K,
        uint32_t N_half,
        uint32_t num_experts)
    {
        T_ = T;
        top_k_ = top_k;
        K_ = K;
        N_half_ = N_half;
        N_ = N_half * 2;
        num_experts_ = num_experts;
        num_half_tiles_ = N_half_ / N_TILE;
        num_total_tiles_ = N_ / N_TILE;
        n_tile_bytes_ = K_ * N_TILE_BYTES;
        expert_bytes_ = static_cast<uint64_t>(num_total_tiles_) * n_tile_bytes_;
        dma_chunks_ = K_ / K_DMA;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x_bf16));
        w13Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(w13_nz));
        w13ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(w13_scale_i64));
        topkIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(topk_ids));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out_f32));

        pipe_->InitBuffer(inQueueW_, BUF_NUM, K_DMA * N_TILE_BYTES);
        pipe_->InitBuffer(inQueueS_, BUF_NUM, 2 * N_TILE * sizeof(int64_t));

        uint32_t meta_align = ((T_ * top_k_ + 7) / 8) * 8;
        if (meta_align < 8) {
            meta_align = 8;
        }
        pipe_->InitBuffer(metaTopkBuf_, meta_align * sizeof(int32_t));

        pipe_->InitBuffer(xB16Buf_, K_ * 16 * sizeof(half));
        pipe_->InitBuffer(wF16Buf_, K_BLK * N_TILE * sizeof(half));
        pipe_->InitBuffer(accF16Buf_, K_BLK * N_TILE * sizeof(half));
        pipe_->InitBuffer(vecF32Buf_, 8 * N_TILE * sizeof(float));
        pipe_->InitBuffer(outQueueY_, 1, N_TILE * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockDim = GetBlockNum();
        uint32_t tasks_per_tok = top_k_ * num_half_tiles_;
        uint32_t total_tasks = T_ * tasks_per_tok;
        if (blockIdx >= total_tasks) {
            return;
        }

        uint32_t total_pairs = T_ * top_k_;
        uint32_t meta_align = ((total_pairs + 7) / 8) * 8;
        if (meta_align < 8) {
            meta_align = 8;
        }

        LocalTensor<int32_t> topkUb = metaTopkBuf_.Get<int32_t>();
        DataCopy(topkUb, topkIdsGm_, meta_align);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        LocalTensor<half> xB16 = xB16Buf_.Get<half>();
        LocalTensor<half> wF16 = wF16Buf_.Get<half>();
        LocalTensor<half> accF16 = accF16Buf_.Get<half>();
        LocalTensor<float> vecF32 = vecF32Buf_.Get<float>();
        LocalTensor<float> gateF32 = vecF32[0 * N_TILE];
        LocalTensor<float> upF32 = vecF32[1 * N_TILE];
        LocalTensor<float> scaleGateF32 = vecF32[2 * N_TILE];
        LocalTensor<float> scaleUpF32 = vecF32[3 * N_TILE];
        LocalTensor<float> tmp1F32 = vecF32[4 * N_TILE];
        LocalTensor<float> tmp2F32 = vecF32[5 * N_TILE];

        uint32_t cur_tok = 0xFFFFFFFFu;
        float cur_x_scale2 = 1.0f;

        uint32_t base_tasks = total_tasks / blockDim;
        uint32_t extra_tasks = total_tasks % blockDim;
        uint32_t c_start = blockIdx * base_tasks + (blockIdx < extra_tasks ? blockIdx : extra_tasks);
        uint32_t c_end = c_start + base_tasks + (blockIdx < extra_tasks ? 1 : 0);
        uint32_t loop_cnt = (T_ <= 2) ? ((total_tasks - 1 - blockIdx) / blockDim + 1) : (c_end - c_start);

        for (uint32_t it = 0; it < loop_cnt; ++it) {
            uint32_t task = (T_ <= 2) ? (blockIdx + it * blockDim) : (c_start + it);
            uint32_t tok = task / tasks_per_tok;
            uint32_t rem = task % tasks_per_tok;
            uint32_t k_idx = rem / num_half_tiles_;
            uint32_t g_tile = rem % num_half_tiles_;

            int32_t eid = topkUb.GetValue(tok * top_k_ + k_idx);
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts_) {
                LocalTensor<float> outLocal = outQueueY_.AllocTensor<float>();
                Duplicate(outLocal, 0.0f, N_TILE);
                outQueueY_.EnQue(outLocal);
                outLocal = outQueueY_.DeQue<float>();
                uint64_t out_off = static_cast<uint64_t>(tok * top_k_ + k_idx) * N_half_ + g_tile * N_TILE;
                DataCopy(outGm_[out_off], outLocal, N_TILE);
                outQueueY_.FreeTensor(outLocal);
                continue;
            }

            if (tok != cur_tok) {
                cur_x_scale2 = PrepareTokenX(tok, xB16, wF16);
                cur_tok = tok;
            }

            CopyInScales(eid, g_tile);
            uint64_t gate_base =
                static_cast<uint64_t>(eid) * expert_bytes_ + static_cast<uint64_t>(g_tile) * n_tile_bytes_;
            uint64_t up_base = static_cast<uint64_t>(eid) * expert_bytes_ +
                               static_cast<uint64_t>(g_tile + num_half_tiles_) * n_tile_bytes_;

            uint32_t total_dmas = 2 * dma_chunks_;
            CopyInWeightChunk(gate_base);

            LocalTensor<uint32_t> sRaw = inQueueS_.DeQue<uint32_t>();
            LocalTensor<float> sRawF32 = sRaw.ReinterpretCast<float>();
            uint64_t rsvdCnt = 0;
            GatherMask(scaleGateF32, sRawF32[0], 1, false, N_TILE, GatherMaskParams{1, 2, 8, 0}, rsvdCnt);
            GatherMask(scaleUpF32, sRawF32[N_TILE * 2], 1, false, N_TILE, GatherMaskParams{1, 2, 8, 0}, rsvdCnt);
            PipeBarrier<PIPE_V>();
            inQueueS_.FreeTensor(sRaw);

            for (uint32_t proj = 0; proj < 2; ++proj) {
                for (uint32_t c = 0; c < dma_chunks_; ++c) {
                    uint32_t global_c = proj * dma_chunks_ + c;
                    if (global_c + 1 < total_dmas) {
                        uint32_t next_proj = (global_c + 1) / dma_chunks_;
                        uint32_t next_c = (global_c + 1) % dma_chunks_;
                        uint64_t next_base = (next_proj == 0 ? gate_base : up_base) +
                                             static_cast<uint64_t>(next_c) * (K_DMA * N_TILE_BYTES);
                        CopyInWeightChunk(next_base);
                    }

                    LocalTensor<uint8_t> wRaw = inQueueW_.DeQue<uint8_t>();

                    for (uint32_t sub = 0; sub < 2; ++sub) {
                        uint32_t k_off = c * K_DMA + sub * K_BLK;
                        LocalTensor<int4b_t> wI4 = wRaw[sub * K_BLK * N_TILE_BYTES].ReinterpretCast<int4b_t>();
                        Cast(wF16, wI4, RoundMode::CAST_NONE, K_BLK * N_TILE);
                        PipeBarrier<PIPE_V>();

                        if (c == 0 && sub == 0) {
                            Mul(accF16[0], wF16[0], xB16[k_off * 16], N_TILE, 255, BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                            Mul(accF16[255 * N_TILE], wF16[255 * N_TILE], xB16[(k_off + 255) * 16], N_TILE, 1,
                                BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                            PipeBarrier<PIPE_V>();
                        } else {
                            Mul(wF16[0], wF16[0], xB16[k_off * 16], N_TILE, 255, BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                            Mul(wF16[255 * N_TILE], wF16[255 * N_TILE], xB16[(k_off + 255) * 16], N_TILE, 1,
                                BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                            PipeBarrier<PIPE_V>();
                            Add(accF16, accF16, wF16, K_BLK * N_TILE);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    inQueueW_.FreeTensor(wRaw);
                }

                Add(accF16[0], accF16[0], accF16[128 * N_TILE], 128 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[64 * N_TILE], 64 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[32 * N_TILE], 32 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[16 * N_TILE], 16 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[8 * N_TILE], 8 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[4 * N_TILE], 4 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[2 * N_TILE], 2 * N_TILE);
                PipeBarrier<PIPE_V>();
                Add(accF16[0], accF16[0], accF16[1 * N_TILE], 1 * N_TILE);
                PipeBarrier<PIPE_V>();

                if (proj == 0) {
                    Cast(gateF32, accF16[0], RoundMode::CAST_NONE, N_TILE);
                } else {
                    Cast(upF32, accF16[0], RoundMode::CAST_NONE, N_TILE);
                }
                PipeBarrier<PIPE_V>();
            }

            Mul(gateF32, gateF32, scaleGateF32, N_TILE);
            Mul(upF32, upF32, scaleUpF32, N_TILE);
            PipeBarrier<PIPE_V>();
            Muls(gateF32, gateF32, cur_x_scale2, N_TILE);
            Muls(upF32, upF32, cur_x_scale2, N_TILE);
            PipeBarrier<PIPE_V>();

            Muls(tmp1F32, gateF32, -1.0f, N_TILE);
            PipeBarrier<PIPE_V>();
            Mins(tmp1F32, tmp1F32, 80.0f, N_TILE);
            PipeBarrier<PIPE_V>();
            Maxs(tmp1F32, tmp1F32, -80.0f, N_TILE);
            PipeBarrier<PIPE_V>();
            Exp(tmp2F32, tmp1F32, N_TILE);
            PipeBarrier<PIPE_V>();
            Adds(tmp2F32, tmp2F32, 1.0f, N_TILE);
            PipeBarrier<PIPE_V>();
            Div(tmp1F32, gateF32, tmp2F32, N_TILE);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> outLocal = outQueueY_.AllocTensor<float>();
            Mul(outLocal, tmp1F32, upF32, N_TILE);
            outQueueY_.EnQue(outLocal);

            outLocal = outQueueY_.DeQue<float>();
            uint64_t out_off = static_cast<uint64_t>(tok * top_k_ + k_idx) * N_half_ + g_tile * N_TILE;
            DataCopy(outGm_[out_off], outLocal, N_TILE);
            outQueueY_.FreeTensor(outLocal);
        }
    }

private:
    __aicore__ inline float PrepareTokenX(uint32_t tok, LocalTensor<half> &xB16, LocalTensor<half> &scratch32KB)
    {
        LocalTensor<float> scratchF32 = scratch32KB.ReinterpretCast<float>();
        LocalTensor<float> xF32 = scratchF32[0];
        LocalTensor<float> xAbsF32 = scratchF32[2048];
        LocalTensor<bfloat16_t> xRawBf16 = scratch32KB[8192].ReinterpretCast<bfloat16_t>();
        LocalTensor<half> xF16 = scratch32KB[10240];
        LocalTensor<float> redWork = scratchF32[6144];
        LocalTensor<float> redDst = scratchF32[6656];

        // Ensure prior PIPE_V reads of wF16/xB16 finish before reusing wF16Buf_
        // for PIPE_MTE2 token input loading when a core switches tokens (T >= 2).
        PipeBarrier<PIPE_ALL>();
        DataCopy(xRawBf16, xGm_[static_cast<uint64_t>(tok) * K_], K_);
        PipeBarrier<PIPE_ALL>();

        Cast(xF32, xRawBf16, RoundMode::CAST_NONE, K_);
        PipeBarrier<PIPE_V>();
        Abs(xAbsF32, xF32, K_);
        PipeBarrier<PIPE_V>();
        ReduceMax<float>(redDst, xAbsF32, redWork, K_, false);
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);

        float x_max = redDst.GetValue(0);
        if (x_max < 1e-6f) {
            x_max = 1e-6f;
        }
        float scale2 = 2.0f * x_max;
        float inv_scale2 = 1.0f / scale2;
        Muls(xF32, xF32, inv_scale2, K_);
        PipeBarrier<PIPE_V>();
        Cast(xF16, xF32, RoundMode::CAST_RINT, K_);
        PipeBarrier<PIPE_V>();

        uint32_t off = 0;
        while (off < K_) {
            uint32_t elems = (K_ - off > 1024) ? 1024 : (K_ - off);
            Brcb(xB16[off * 16], xF16[off], elems / 8, BrcbRepeatParams{1, 8});
            off += elems;
        }
        PipeBarrier<PIPE_V>();
        return scale2;
    }

    __aicore__ inline void CopyInWeightChunk(uint64_t byte_off)
    {
        LocalTensor<uint8_t> wLocal = inQueueW_.AllocTensor<uint8_t>();
        DataCopy(wLocal, w13Gm_[byte_off], K_DMA * N_TILE_BYTES);
        inQueueW_.EnQue(wLocal);
    }

    __aicore__ inline void CopyInScales(int32_t eid, uint32_t g_tile)
    {
        LocalTensor<uint32_t> sLocal = inQueueS_.AllocTensor<uint32_t>();
        uint64_t gate_s_off = (static_cast<uint64_t>(eid) * N_ + static_cast<uint64_t>(g_tile) * N_TILE) * 2;
        uint64_t up_s_off =
            (static_cast<uint64_t>(eid) * N_ + static_cast<uint64_t>(g_tile + num_half_tiles_) * N_TILE) * 2;
        DataCopy(sLocal[0], w13ScaleGm_[gate_s_off], N_TILE * 2);
        DataCopy(sLocal[N_TILE * 2], w13ScaleGm_[up_s_off], N_TILE * 2);
        inQueueS_.EnQue(sLocal);
    }

    TPipe *pipe_;
    TQue<QuePosition::VECIN, BUF_NUM> inQueueW_, inQueueS_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TBuf<TPosition::VECCALC> metaTopkBuf_, xB16Buf_, wF16Buf_, accF16Buf_, vecF32Buf_;

    GlobalTensor<bfloat16_t> xGm_;
    GlobalTensor<uint8_t> w13Gm_;
    GlobalTensor<uint32_t> w13ScaleGm_;
    GlobalTensor<int32_t> topkIdsGm_;
    GlobalTensor<float> outGm_;

    uint32_t T_{0}, top_k_{0}, K_{0}, N_half_{0}, N_{0}, num_experts_{0};
    uint32_t num_half_tiles_{0}, num_total_tiles_{0}, n_tile_bytes_{0}, dma_chunks_{0};
    uint64_t expert_bytes_{0};
};

}  // namespace

extern "C" __global__ __aicore__ void w4a8_small_m_gmm1_swiglu_kernel(
    GM_ADDR x_bf16,
    GM_ADDR w13_nz,
    GM_ADDR w13_scale_i64,
    GM_ADDR topk_ids,
    GM_ADDR out_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t K,
    uint32_t N_half,
    uint32_t num_experts)
{
    AscendC::TPipe pipe;
    W4A8SmallMGmm1Swiglu op(&pipe);
    op.Init(x_bf16, w13_nz, w13_scale_i64, topk_ids, out_f32, T, top_k, K, N_half, num_experts);
    op.Process();
}

#endif

namespace vllm_ascend {

extern void w4a8_small_m_gmm1_swiglu_impl(
    void *stream,
    uint32_t block_dim,
    void *x_bf16,
    void *w13_nz,
    void *w13_scale_i64,
    void *topk_ids,
    void *out_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t K,
    uint32_t N_half,
    uint32_t num_experts)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    w4a8_small_m_gmm1_swiglu_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<uint8_t *>(x_bf16),
        reinterpret_cast<uint8_t *>(w13_nz),
        reinterpret_cast<uint8_t *>(w13_scale_i64),
        reinterpret_cast<uint8_t *>(topk_ids),
        reinterpret_cast<uint8_t *>(out_f32),
        T, top_k, K, N_half, num_experts);
#else
    (void)stream;
    (void)block_dim;
    (void)x_bf16;
    (void)w13_nz;
    (void)w13_scale_i64;
    (void)topk_ids;
    (void)out_f32;
    (void)T;
    (void)top_k;
    (void)K;
    (void)N_half;
    (void)num_experts;
#endif
}

}  // namespace vllm_ascend
