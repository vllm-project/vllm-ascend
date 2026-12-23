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

class W4A8SmallMGmm2UnpermuteF32 {
public:
    static constexpr uint32_t MAX_K_BLK = 512;
    static constexpr uint32_t MAX_GRP = 8;

    __aicore__ inline W4A8SmallMGmm2UnpermuteF32(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR act_f32,
        GM_ADDR w2_nz,
        GM_ADDR w2_scale_i64,
        GM_ADDR topk_ids,
        GM_ADDR probs,
        GM_ADDR out_bf16,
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

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(act_f32));
        w2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(w2_nz));
        w2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(w2_scale_i64));
        topkIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(topk_ids));
        probsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(probs));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out_bf16));

        pipe_->InitBuffer(inQueueW_, BUF_NUM, n_tile_bytes_);
        pipe_->InitBuffer(inQueueX_, BUF_NUM, K_ * sizeof(float));
        pipe_->InitBuffer(inQueueS_, BUF_NUM, N_TILE * sizeof(int64_t));

        uint32_t meta_align = ((T_ * top_k_ + 7) / 8) * 8;
        if (meta_align < 8) {
            meta_align = 8;
        }
        pipe_->InitBuffer(metaTopkBuf_, meta_align * sizeof(int32_t));
        pipe_->InitBuffer(metaProbBuf_, meta_align * sizeof(float));

        pipe_->InitBuffer(wF16Buf_, k_blk_ * N_TILE * sizeof(half));
        // For K == 512 fast path, allocate full 64 KB xB64Buf_ for 128-wide Mul;
        // for other K, allocate k_blk_ * 16 halves for standard Brcb broadcast.
        uint32_t xb_elems = (K_ == MAX_K_BLK) ? (MAX_K_BLK * N_TILE) : (k_blk_ * 16);
        pipe_->InitBuffer(xB64Buf_, xb_elems * sizeof(half));
        pipe_->InitBuffer(xF16Buf_, K_ * sizeof(half));
        pipe_->InitBuffer(xTmpF32Buf_, (K_ + 128) * sizeof(float));
        pipe_->InitBuffer(accBuf_, (2 + MAX_GRP) * N_TILE * sizeof(float));
        pipe_->InitBuffer(wScaleF32Buf_, N_TILE * sizeof(float));
        pipe_->InitBuffer(outQueueY_, 1, MAX_GRP * N_TILE * sizeof(bfloat16_t));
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
        LocalTensor<float> probUb = metaProbBuf_.Get<float>();
        DataCopy(topkUb, topkIdsGm_, meta_align);
        DataCopy(probUb, probsGm_, meta_align);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        LocalTensor<float> allAcc = accBuf_.Get<float>();
        LocalTensor<float> chunkF32 = allAcc[0 * N_TILE];
        LocalTensor<float> expertAcc = allAcc[1 * N_TILE];
        LocalTensor<float> finalAcc = allAcc[2 * N_TILE];
        LocalTensor<half> wF16 = wF16Buf_.Get<half>();
        LocalTensor<half> xB64 = xB64Buf_.Get<half>();
        LocalTensor<half> xF16 = xF16Buf_.Get<half>();
        LocalTensor<float> xTmp = xTmpF32Buf_.Get<float>();
        LocalTensor<float> xAbsF32 = xTmp[0];
        LocalTensor<float> redWork = xTmp[K_];
        LocalTensor<float> redDst = xTmp[K_ + 64];
        LocalTensor<float> wScaleF32 = wScaleF32Buf_.Get<float>();

        uint32_t base_tasks = total_tasks / blockDim;
        uint32_t extra_tasks = total_tasks % blockDim;
        uint32_t t_start = blockIdx * base_tasks + (blockIdx < extra_tasks ? blockIdx : extra_tasks);
        uint32_t t_end = t_start + base_tasks + (blockIdx < extra_tasks ? 1 : 0);

        uint32_t cur = t_start;
        while (cur < t_end) {
            uint32_t tok = cur / num_n_tiles_;
            uint32_t nt_start = cur % num_n_tiles_;
            uint32_t tok_end = (tok + 1) * num_n_tiles_;
            uint32_t grp_end = t_end < tok_end ? t_end : tok_end;
            uint32_t nt_cnt = (K_ == MAX_K_BLK) ? (grp_end - cur) : 1;
            if (nt_cnt > MAX_GRP) {
                nt_cnt = MAX_GRP;
            }

            Duplicate(finalAcc, 0.0f, nt_cnt * N_TILE);
            PipeBarrier<PIPE_V>();

            int32_t valid_eids[MAX_TOPK];
            int32_t valid_rows[MAX_TOPK];
            float valid_probs[MAX_TOPK];
            uint32_t n_valid = 0;

            uint32_t base_pair = tok * top_k_;
            for (uint32_t k = 0; k < top_k_; ++k) {
                int32_t eid = topkUb.GetValue(base_pair + k);
                if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts_) {
                    valid_eids[n_valid] = eid;
                    valid_rows[n_valid] = static_cast<int32_t>(base_pair + k);
                    valid_probs[n_valid] = probUb.GetValue(base_pair + k);
                    ++n_valid;
                }
            }

            if (n_valid > 0 && K_ == MAX_K_BLK && nt_cnt >= 2) {
                // Multi-tile hoisted-expert fast path (K == 512, nt_cnt >= 2):
                // prepares act_f32 once per expert; for nt_cnt >= 3 expands xB64
                // once and executes full 128-wide vector Mul across all tiles.
                uint32_t total_ws = n_valid * nt_cnt;
                CopyInX(valid_rows[0]);
                CopyInWS(valid_eids[0], nt_start);

                for (uint32_t e = 0; e < n_valid; ++e) {
                    if (e + 1 < n_valid) {
                        CopyInX(valid_rows[e + 1]);
                    }
                    LocalTensor<float> xRaw = inQueueX_.DeQue<float>();
                    Abs(xAbsF32, xRaw, K_);
                    PipeBarrier<PIPE_V>();
                    ReduceMax<float>(redDst, xAbsF32, redWork, K_, false);
                    SetFlag<HardEvent::V_S>(EVENT_ID1);
                    WaitFlag<HardEvent::V_S>(EVENT_ID1);
                    float x_max = redDst.GetValue(0);
                    if (x_max < 1e-6f) {
                        x_max = 1e-6f;
                    }
                    float coeff = x_max * valid_probs[e];
                    Muls(xAbsF32, xRaw, 1.0f / x_max, K_);
                    PipeBarrier<PIPE_V>();
                    inQueueX_.FreeTensor(xRaw);
                    Cast(xF16, xAbsF32, RoundMode::CAST_RINT, K_);
                    PipeBarrier<PIPE_V>();

                    if (nt_cnt >= 3) {
                        Brcb(wF16, xF16, 64, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                        Copy(xB64[0], wF16[0], N_TILE, 255, CopyRepeatParams{1, 0, 4, 1});
                        Copy(xB64[255 * N_TILE], wF16[255 * 16], N_TILE, 255, CopyRepeatParams{1, 0, 4, 1});
                        Copy(xB64[510 * N_TILE], wF16[510 * 16], N_TILE, 2, CopyRepeatParams{1, 0, 4, 1});
                        PipeBarrier<PIPE_V>();
                    } else {
                        Brcb(xB64, xF16, 64, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();
                    }

                    for (uint32_t ti = 0; ti < nt_cnt; ++ti) {
                        uint32_t ws_idx = e * nt_cnt + ti;
                        if (ws_idx + 1 < total_ws) {
                            uint32_t n_e = (ws_idx + 1) / nt_cnt;
                            uint32_t n_ti = (ws_idx + 1) % nt_cnt;
                            CopyInWS(valid_eids[n_e], nt_start + n_ti);
                        }

                        LocalTensor<uint8_t> wRaw = inQueueW_.DeQue<uint8_t>();
                        LocalTensor<uint32_t> sRaw = inQueueS_.DeQue<uint32_t>();
                        LocalTensor<int4b_t> wI4 = wRaw.ReinterpretCast<int4b_t>();
                        Cast(wF16, wI4, RoundMode::CAST_NONE, MAX_K_BLK * N_TILE);
                        uint64_t rsvdCnt = 0;
                        LocalTensor<float> sRawF32 = sRaw.ReinterpretCast<float>();
                        GatherMask(wScaleF32, sRawF32, 1, false, N_TILE, GatherMaskParams{1, 2, 8, 0}, rsvdCnt);
                        PipeBarrier<PIPE_V>();
                        inQueueW_.FreeTensor(wRaw);
                        inQueueS_.FreeTensor(sRaw);

                        if (nt_cnt >= 3) {
                            Mul(wF16, wF16, xB64, MAX_K_BLK * N_TILE);
                        } else {
                            Mul(wF16[0], wF16[0], xB64[0], N_TILE, 255, BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                            Mul(wF16[255 * N_TILE], wF16[255 * N_TILE], xB64[255 * 16], N_TILE, 255,
                                BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                            Mul(wF16[510 * N_TILE], wF16[510 * N_TILE], xB64[510 * 16], N_TILE, 2,
                                BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        }
                        PipeBarrier<PIPE_V>();

                        Reduce512x64(wF16);
                        Cast(expertAcc, wF16[0], RoundMode::CAST_NONE, N_TILE);
                        PipeBarrier<PIPE_V>();
                        Mul(expertAcc, expertAcc, wScaleF32, N_TILE);
                        PipeBarrier<PIPE_V>();
                        Axpy(finalAcc[ti * N_TILE], expertAcc, coeff, N_TILE);
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else if (n_valid > 0) {
                CopyInX(valid_rows[0]);
                CopyInWS(valid_eids[0], nt_start);
                for (uint32_t e = 0; e < n_valid; ++e) {
                    if (e + 1 < n_valid) {
                        CopyInX(valid_rows[e + 1]);
                        CopyInWS(valid_eids[e + 1], nt_start);
                    }
                    LocalTensor<uint8_t> wRaw = inQueueW_.DeQue<uint8_t>();
                    LocalTensor<float> xRaw = inQueueX_.DeQue<float>();
                    LocalTensor<uint32_t> sRaw = inQueueS_.DeQue<uint32_t>();

                    Abs(xAbsF32, xRaw, K_);
                    uint64_t rsvdCnt = 0;
                    LocalTensor<float> sRawF32 = sRaw.ReinterpretCast<float>();
                    GatherMask(wScaleF32, sRawF32, 1, false, N_TILE, GatherMaskParams{1, 2, 8, 0}, rsvdCnt);
                    PipeBarrier<PIPE_V>();
                    inQueueS_.FreeTensor(sRaw);

                    ReduceMax<float>(redDst, xAbsF32, redWork, K_, false);
                    SetFlag<HardEvent::V_S>(EVENT_ID1);

                    if (K_ == MAX_K_BLK) {
                        LocalTensor<int4b_t> wI4 = wRaw.ReinterpretCast<int4b_t>();
                        Cast(wF16, wI4, RoundMode::CAST_NONE, MAX_K_BLK * N_TILE);

                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                        float x_max = redDst.GetValue(0);
                        if (x_max < 1e-6f) {
                            x_max = 1e-6f;
                        }
                        Muls(xAbsF32, xRaw, 1.0f / x_max, K_);
                        PipeBarrier<PIPE_V>();
                        inQueueX_.FreeTensor(xRaw);
                        inQueueW_.FreeTensor(wRaw);

                        Cast(xF16, xAbsF32, RoundMode::CAST_RINT, K_);
                        PipeBarrier<PIPE_V>();
                        Brcb(xB64, xF16, 64, BrcbRepeatParams{1, 8});
                        PipeBarrier<PIPE_V>();

                        Mul(wF16[0], wF16[0], xB64[0], N_TILE, 255, BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        Mul(wF16[255 * N_TILE], wF16[255 * N_TILE], xB64[255 * 16], N_TILE, 255,
                            BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        Mul(wF16[510 * N_TILE], wF16[510 * N_TILE], xB64[510 * 16], N_TILE, 2,
                            BinaryRepeatParams{1, 1, 0, 4, 4, 1});
                        PipeBarrier<PIPE_V>();

                        Reduce512x64(wF16);
                        Cast(expertAcc, wF16[0], RoundMode::CAST_NONE, N_TILE);
                        PipeBarrier<PIPE_V>();
                        Mul(expertAcc, expertAcc, wScaleF32, N_TILE);
                        PipeBarrier<PIPE_V>();
                        Axpy(finalAcc, expertAcc, x_max * valid_probs[e], N_TILE);
                        PipeBarrier<PIPE_V>();
                    } else {
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                        float x_max = redDst.GetValue(0);
                        if (x_max < 1e-6f) {
                            x_max = 1e-6f;
                        }
                        Muls(xAbsF32, xRaw, 1.0f / x_max, K_);
                        PipeBarrier<PIPE_V>();
                        inQueueX_.FreeTensor(xRaw);
                        Cast(xF16, xAbsF32, RoundMode::CAST_RINT, K_);
                        PipeBarrier<PIPE_V>();

                        Duplicate(expertAcc, 0.0f, N_TILE);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t k_base = 0; k_base < K_; k_base += k_blk_) {
                            LocalTensor<int4b_t> wChunkI4 = wRaw[k_base * N_TILE_BYTES].ReinterpretCast<int4b_t>();
                            Cast(wF16, wChunkI4, RoundMode::CAST_NONE, k_blk_ * N_TILE);
                            Brcb(xB64, xF16[k_base], k_blk_ / 8, BrcbRepeatParams{1, 8});
                            PipeBarrier<PIPE_V>();

                            uint32_t rem = k_blk_;
                            uint32_t off = 0;
                            while (rem > 0) {
                                uint32_t step = rem > 255 ? 255 : rem;
                                Mul(wF16[off * N_TILE], wF16[off * N_TILE], xB64[off * 16], N_TILE, step,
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
                        Mul(expertAcc, expertAcc, wScaleF32, N_TILE);
                        PipeBarrier<PIPE_V>();
                        Axpy(finalAcc, expertAcc, x_max * valid_probs[e], N_TILE);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            LocalTensor<bfloat16_t> outLocal = outQueueY_.AllocTensor<bfloat16_t>();
            Cast(outLocal, finalAcc, RoundMode::CAST_RINT, nt_cnt * N_TILE);
            outQueueY_.EnQue(outLocal);

            outLocal = outQueueY_.DeQue<bfloat16_t>();
            uint64_t out_off = static_cast<uint64_t>(tok) * N_ + static_cast<uint64_t>(nt_start) * N_TILE;
            DataCopy(outGm_[out_off], outLocal, nt_cnt * N_TILE);
            outQueueY_.FreeTensor(outLocal);

            cur += nt_cnt;
        }
    }

private:
    __aicore__ inline void Reduce512x64(LocalTensor<half> &wF16)
    {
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
    }

    __aicore__ inline void CopyInX(int32_t ridx)
    {
        LocalTensor<float> xLocal = inQueueX_.AllocTensor<float>();
        DataCopy(xLocal, xGm_[static_cast<uint64_t>(ridx) * K_], K_);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInWS(int32_t eid, uint32_t n_tile)
    {
        LocalTensor<uint8_t> wLocal = inQueueW_.AllocTensor<uint8_t>();
        uint64_t w_off = static_cast<uint64_t>(eid) * expert_bytes_ + static_cast<uint64_t>(n_tile) * n_tile_bytes_;
        DataCopy(wLocal, w2Gm_[w_off], n_tile_bytes_);
        inQueueW_.EnQue(wLocal);

        LocalTensor<uint32_t> sLocal = inQueueS_.AllocTensor<uint32_t>();
        uint64_t s_off = (static_cast<uint64_t>(eid) * N_ + static_cast<uint64_t>(n_tile) * N_TILE) * 2;
        DataCopy(sLocal, w2ScaleGm_[s_off], N_TILE * 2);
        inQueueS_.EnQue(sLocal);
    }

    TPipe *pipe_;
    TQue<QuePosition::VECIN, BUF_NUM> inQueueW_, inQueueX_, inQueueS_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TBuf<TPosition::VECCALC> metaTopkBuf_, metaProbBuf_;
    TBuf<TPosition::VECCALC> wF16Buf_, xB64Buf_, xF16Buf_, xTmpF32Buf_, accBuf_, wScaleF32Buf_;

    GlobalTensor<float> xGm_;
    GlobalTensor<uint8_t> w2Gm_;
    GlobalTensor<uint32_t> w2ScaleGm_;
    GlobalTensor<int32_t> topkIdsGm_;
    GlobalTensor<float> probsGm_;
    GlobalTensor<bfloat16_t> outGm_;

    uint32_t T_{0}, top_k_{0}, K_{0}, N_{0}, num_experts_{0};
    uint32_t num_n_tiles_{0}, n_tile_bytes_{0}, k_blk_{MAX_K_BLK};
    uint64_t expert_bytes_{0};
};

}  // namespace

extern "C" __global__ __aicore__ void w4a8_small_m_gmm2_unpermute_f32_kernel(
    GM_ADDR act_f32,
    GM_ADDR w2_nz,
    GM_ADDR w2_scale_i64,
    GM_ADDR topk_ids,
    GM_ADDR probs,
    GM_ADDR out_bf16,
    uint32_t T,
    uint32_t top_k,
    uint32_t K,
    uint32_t N,
    uint32_t num_experts)
{
    AscendC::TPipe pipe;
    W4A8SmallMGmm2UnpermuteF32 op(&pipe);
    op.Init(act_f32, w2_nz, w2_scale_i64, topk_ids, probs, out_bf16, T, top_k, K, N, num_experts);
    op.Process();
}

#endif

namespace vllm_ascend {

extern void w4a8_small_m_gmm2_unpermute_f32_impl(
    void *stream,
    uint32_t block_dim,
    void *act_f32,
    void *w2_nz,
    void *w2_scale_i64,
    void *topk_ids,
    void *probs,
    void *out_bf16,
    uint32_t T,
    uint32_t top_k,
    uint32_t K,
    uint32_t N,
    uint32_t num_experts)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    w4a8_small_m_gmm2_unpermute_f32_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<uint8_t *>(act_f32),
        reinterpret_cast<uint8_t *>(w2_nz),
        reinterpret_cast<uint8_t *>(w2_scale_i64),
        reinterpret_cast<uint8_t *>(topk_ids),
        reinterpret_cast<uint8_t *>(probs),
        reinterpret_cast<uint8_t *>(out_bf16),
        T, top_k, K, N, num_experts);
#else
    (void)stream;
    (void)block_dim;
    (void)act_f32;
    (void)w2_nz;
    (void)w2_scale_i64;
    (void)topk_ids;
    (void)probs;
    (void)out_bf16;
    (void)T;
    (void)top_k;
    (void)K;
    (void)N;
    (void)num_experts;
#endif
}

}  // namespace vllm_ascend
