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
constexpr uint32_t MAX_TOPK = 16;
constexpr uint32_t BUF_NUM = 2;

class W4A8SmallMGmm2UnpermuteInt8 {
public:
    static constexpr uint32_t MAX_K_BLK = 512;

    __aicore__ inline W4A8SmallMGmm2UnpermuteInt8(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR x_scale,
        GM_ADDR w2_nz,
        GM_ADDR w2_scale_i64,
        GM_ADDR topk_ids,
        GM_ADDR expanded_row_idx,
        GM_ADDR probs,
        GM_ADDR out,
        uint32_t T,
        uint32_t top_k,
        uint32_t K,
        uint32_t N,
        uint32_t num_experts)
    {
        T_ = T;
        top_k_ = top_k;
        K_ = K;
        N_ = N;
        num_experts_ = num_experts;
        num_n_tiles_ = N_ / N_TILE;
        n_tile_bytes_ = K_ * N_TILE_BYTES;
        expert_bytes_ = static_cast<uint64_t>(num_n_tiles_) * n_tile_bytes_;
        k_blk_ = (K_ >= MAX_K_BLK && (K_ % MAX_K_BLK == 0)) ? MAX_K_BLK : 128;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x));
        xScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x_scale));
        w2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(w2_nz));
        w2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(w2_scale_i64));
        topkIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(topk_ids));
        rowIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(expanded_row_idx));
        probsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(probs));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

        pipe_->InitBuffer(inQueueW_, BUF_NUM, n_tile_bytes_);
        pipe_->InitBuffer(inQueueX_, BUF_NUM, K_ * sizeof(int8_t));
        pipe_->InitBuffer(inQueueS_, BUF_NUM, N_TILE * sizeof(int64_t));

        uint32_t meta_align = ((T_ * top_k_ + 7) / 8) * 8;
        if (meta_align < 8) {
            meta_align = 8;
        }
        pipe_->InitBuffer(metaTopkBuf_, meta_align * sizeof(int32_t));
        pipe_->InitBuffer(metaRowBuf_, meta_align * sizeof(int32_t));
        pipe_->InitBuffer(metaProbBuf_, meta_align * sizeof(float));
        pipe_->InitBuffer(metaXScaleBuf_, meta_align * sizeof(float));

        pipe_->InitBuffer(wF16Buf_, k_blk_ * N_TILE * sizeof(half));
        pipe_->InitBuffer(xF16Buf_, K_ * sizeof(half));
        pipe_->InitBuffer(xB16Buf_, k_blk_ * 16 * sizeof(half));
        pipe_->InitBuffer(accBuf_, 3 * N_TILE * sizeof(float));
        pipe_->InitBuffer(wScaleF32Buf_, N_TILE * sizeof(float));
        pipe_->InitBuffer(outQueueY_, 1, N_TILE * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockDim = GetBlockNum();
        uint32_t total_tasks = T_ * num_n_tiles_;
        if (blockIdx >= total_tasks) {
            return;
        }

        uint32_t total_pairs = T_ * top_k_;
        uint32_t meta_align = ((total_pairs + 7) / 8) * 8;
        if (meta_align < 8) {
            meta_align = 8;
        }

        LocalTensor<int32_t> topkUb = metaTopkBuf_.Get<int32_t>();
        LocalTensor<int32_t> rowUb = metaRowBuf_.Get<int32_t>();
        LocalTensor<float> probUb = metaProbBuf_.Get<float>();
        LocalTensor<float> xScaleUb = metaXScaleBuf_.Get<float>();

        DataCopy(topkUb, topkIdsGm_, meta_align);
        DataCopy(rowUb, rowIdxGm_, meta_align);
        DataCopy(probUb, probsGm_, meta_align);
        DataCopy(xScaleUb, xScaleGm_, meta_align);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        LocalTensor<float> allAcc = accBuf_.Get<float>();
        LocalTensor<float> chunkF32 = allAcc[0 * N_TILE];
        LocalTensor<float> expertAcc = allAcc[1 * N_TILE];
        LocalTensor<float> finalAcc = allAcc[2 * N_TILE];
        LocalTensor<half> wF16 = wF16Buf_.Get<half>();
        LocalTensor<half> xF16 = xF16Buf_.Get<half>();
        LocalTensor<half> xB16 = xB16Buf_.Get<half>();
        LocalTensor<float> wScaleF32 = wScaleF32Buf_.Get<float>();

        const half invScale = static_cast<half>(1.0f / 128.0f);

        for (uint32_t task = blockIdx; task < total_tasks; task += blockDim) {
            uint32_t tok = task / num_n_tiles_;
            uint32_t n_tile = task % num_n_tiles_;

            Duplicate(finalAcc, 0.0f, N_TILE);
            PipeBarrier<PIPE_V>();

            int32_t valid_eids[MAX_TOPK];
            int32_t valid_rows[MAX_TOPK];
            float valid_scales[MAX_TOPK];
            uint32_t n_valid = 0;

            uint32_t base_pair = tok * top_k_;
            for (uint32_t k = 0; k < top_k_; ++k) {
                int32_t eid = topkUb.GetValue(base_pair + k);
                int32_t ridx = rowUb.GetValue(base_pair + k);
                if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts_ && ridx >= 0) {
                    valid_eids[n_valid] = eid;
                    valid_rows[n_valid] = ridx;
                    valid_scales[n_valid] = 128.0f * xScaleUb.GetValue(ridx) * probUb.GetValue(base_pair + k);
                    ++n_valid;
                }
            }

            if (n_valid > 0) {
                CopyInExpert(valid_eids[0], valid_rows[0], n_tile);

                for (uint32_t e = 0; e < n_valid; ++e) {
                    if (e + 1 < n_valid) {
                        CopyInExpert(valid_eids[e + 1], valid_rows[e + 1], n_tile);
                    }

                    LocalTensor<uint8_t> wRaw = inQueueW_.DeQue<uint8_t>();
                    LocalTensor<int8_t> xRaw = inQueueX_.DeQue<int8_t>();
                    LocalTensor<uint32_t> sRaw = inQueueS_.DeQue<uint32_t>();

                    Cast(xF16, xRaw, RoundMode::CAST_NONE, K_);
                    uint64_t rsvdCnt = 0;
                    LocalTensor<float> sRawF32 = sRaw.ReinterpretCast<float>();
                    GatherMask(wScaleF32, sRawF32, 1, false, N_TILE, GatherMaskParams{1, 2, 8, 0}, rsvdCnt);
                    PipeBarrier<PIPE_V>();
                    inQueueX_.FreeTensor(xRaw);
                    inQueueS_.FreeTensor(sRaw);

                    Muls(xF16, xF16, invScale, K_);
                    if (k_blk_ == MAX_K_BLK && K_ == MAX_K_BLK) {
                        LocalTensor<int4b_t> wI4 = wRaw.ReinterpretCast<int4b_t>();
                        Cast(wF16, wI4, RoundMode::CAST_NONE, MAX_K_BLK * N_TILE);
                        PipeBarrier<PIPE_V>();
                        inQueueW_.FreeTensor(wRaw);

                        Brcb(xB16, xF16, 64, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();

                        Mul(wF16[0], wF16[0], xB16[0], N_TILE, 255, BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        Mul(wF16[255 * N_TILE], wF16[255 * N_TILE], xB16[255 * 16], N_TILE, 255,
                            BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        Mul(wF16[510 * N_TILE], wF16[510 * N_TILE], xB16[510 * 16], N_TILE, 2,
                            BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        PipeBarrier<PIPE_V>();

                        Add(wF16[0], wF16[0], wF16[256 * N_TILE], 256 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[128 * N_TILE], 128 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[64 * N_TILE], 64 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[32 * N_TILE], 32 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[16 * N_TILE], 16 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[8 * N_TILE], 8 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[4 * N_TILE], 4 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[2 * N_TILE], 2 * N_TILE);
                        PipeBarrier<PIPE_V>();
                        Add(wF16[0], wF16[0], wF16[1 * N_TILE], 1 * N_TILE);
                        PipeBarrier<PIPE_V>();

                        Cast(expertAcc, wF16[0], RoundMode::CAST_NONE, N_TILE);
                        PipeBarrier<PIPE_V>();
                    } else {
                        Duplicate(expertAcc, 0.0f, N_TILE);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t k_base = 0; k_base < K_; k_base += k_blk_) {
                            LocalTensor<int4b_t> wChunkI4 = wRaw[k_base * N_TILE_BYTES].ReinterpretCast<int4b_t>();
                            Cast(wF16, wChunkI4, RoundMode::CAST_NONE, k_blk_ * N_TILE);
                            Brcb(xB16, xF16[k_base], k_blk_ / 8, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();

                            uint32_t rem = k_blk_, off = 0;
                            while (rem > 0) {
                                uint32_t step = rem > 255 ? 255 : rem;
                                Mul(wF16[off * N_TILE], wF16[off * N_TILE], xB16[off * 16], N_TILE, step,
                                    BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                                off += step;
                                rem -= step;
                            }
                            PipeBarrier<PIPE_V>();
                            for (uint32_t stride = k_blk_ / 2; stride >= 1; stride >>= 1) {
                                Add(wF16[0], wF16[0], wF16[stride * N_TILE], stride * N_TILE);
                                PipeBarrier<PIPE_V>();
                            }
                            Cast(chunkF32, wF16[0], RoundMode::CAST_NONE, N_TILE);
                            PipeBarrier<PIPE_V>();
                            Add(expertAcc, expertAcc, chunkF32, N_TILE);
                            PipeBarrier<PIPE_V>();
                        }
                        inQueueW_.FreeTensor(wRaw);
                    }

                    Mul(expertAcc, expertAcc, wScaleF32, N_TILE);
                    PipeBarrier<PIPE_V>();
                    Axpy(finalAcc, expertAcc, valid_scales[e], N_TILE);
                    PipeBarrier<PIPE_V>();
                }
            }

            LocalTensor<bfloat16_t> outLocal = outQueueY_.AllocTensor<bfloat16_t>();
            Cast(outLocal, finalAcc, RoundMode::CAST_RINT, N_TILE);
            outQueueY_.EnQue(outLocal);

            outLocal = outQueueY_.DeQue<bfloat16_t>();
            uint64_t out_off = static_cast<uint64_t>(tok) * N_ + static_cast<uint64_t>(n_tile) * N_TILE;
            DataCopy(outGm_[out_off], outLocal, N_TILE);
            outQueueY_.FreeTensor(outLocal);
        }
    }

private:
    __aicore__ inline void CopyInExpert(int32_t eid, int32_t ridx, uint32_t n_tile)
    {
        LocalTensor<uint8_t> wLocal = inQueueW_.AllocTensor<uint8_t>();
        uint64_t w_off = static_cast<uint64_t>(eid) * expert_bytes_ + static_cast<uint64_t>(n_tile) * n_tile_bytes_;
        DataCopy(wLocal, w2Gm_[w_off], n_tile_bytes_);
        inQueueW_.EnQue(wLocal);

        LocalTensor<int8_t> xLocal = inQueueX_.AllocTensor<int8_t>();
        uint64_t x_off = static_cast<uint64_t>(ridx) * K_;
        DataCopy(xLocal, xGm_[x_off], K_);
        inQueueX_.EnQue(xLocal);

        LocalTensor<uint32_t> sLocal = inQueueS_.AllocTensor<uint32_t>();
        uint64_t s_off = (static_cast<uint64_t>(eid) * N_ + static_cast<uint64_t>(n_tile) * N_TILE) * 2;
        DataCopy(sLocal, w2ScaleGm_[s_off], N_TILE * 2);
        inQueueS_.EnQue(sLocal);
    }

    TPipe *pipe_;
    TQue<QuePosition::VECIN, BUF_NUM> inQueueW_, inQueueX_, inQueueS_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TBuf<TPosition::VECCALC> metaTopkBuf_, metaRowBuf_, metaProbBuf_, metaXScaleBuf_;
    TBuf<TPosition::VECCALC> wF16Buf_, xF16Buf_, xB16Buf_, accBuf_, wScaleF32Buf_;

    GlobalTensor<int8_t> xGm_;
    GlobalTensor<float> xScaleGm_;
    GlobalTensor<uint8_t> w2Gm_;
    GlobalTensor<uint32_t> w2ScaleGm_;
    GlobalTensor<int32_t> topkIdsGm_;
    GlobalTensor<int32_t> rowIdxGm_;
    GlobalTensor<float> probsGm_;
    GlobalTensor<bfloat16_t> outGm_;

    uint32_t T_{0}, top_k_{0}, K_{0}, N_{0}, num_experts_{0};
    uint32_t num_n_tiles_{0}, n_tile_bytes_{0}, k_blk_{MAX_K_BLK};
    uint64_t expert_bytes_{0};
};

}  // namespace

extern "C" __global__ __aicore__ void w4a8_small_m_gmm2_unpermute_kernel(
    GM_ADDR x,
    GM_ADDR x_scale,
    GM_ADDR w2_nz,
    GM_ADDR w2_scale_i64,
    GM_ADDR topk_ids,
    GM_ADDR expanded_row_idx,
    GM_ADDR probs,
    GM_ADDR out,
    uint32_t T,
    uint32_t top_k,
    uint32_t K,
    uint32_t N,
    uint32_t num_experts)
{
    AscendC::TPipe pipe;
    W4A8SmallMGmm2UnpermuteInt8 op(&pipe);
    op.Init(x, x_scale, w2_nz, w2_scale_i64, topk_ids, expanded_row_idx, probs, out, T, top_k, K, N, num_experts);
    op.Process();
}

#endif

namespace vllm_ascend {

extern void w4a8_small_m_gmm2_unpermute_impl(
    void *stream,
    uint32_t block_dim,
    void *x,
    void *x_scale,
    void *w2_nz,
    void *w2_scale_i64,
    void *topk_ids,
    void *expanded_row_idx,
    void *probs,
    void *out,
    uint32_t T,
    uint32_t top_k,
    uint32_t K,
    uint32_t N,
    uint32_t num_experts)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    w4a8_small_m_gmm2_unpermute_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<uint8_t *>(x),
        reinterpret_cast<uint8_t *>(x_scale),
        reinterpret_cast<uint8_t *>(w2_nz),
        reinterpret_cast<uint8_t *>(w2_scale_i64),
        reinterpret_cast<uint8_t *>(topk_ids),
        reinterpret_cast<uint8_t *>(expanded_row_idx),
        reinterpret_cast<uint8_t *>(probs),
        reinterpret_cast<uint8_t *>(out),
        T, top_k, K, N, num_experts);
#else
    (void)stream;
    (void)block_dim;
    (void)x;
    (void)x_scale;
    (void)w2_nz;
    (void)w2_scale_i64;
    (void)topk_ids;
    (void)expanded_row_idx;
    (void)probs;
    (void)out;
    (void)T;
    (void)top_k;
    (void)K;
    (void)N;
    (void)num_experts;
#endif
}

}  // namespace vllm_ascend
