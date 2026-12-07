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
#include "types.h"

#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

class GdnRecoverSSMStepMetaKernel {
public:
    __aicore__ inline GdnRecoverSSMStepMetaKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR starts_gm,
        GM_ADDR slots_gm,
        GM_ADDR meta_gm,
        int32_t tokens,
        int32_t rows,
        int32_t index_stride,
        int32_t pages,
        int32_t page_rows,
        int32_t write_row_map)
    {
        tokens_ = tokens;
        rows_ = rows;
        index_stride_ = index_stride;
        pages_ = pages;
        page_rows_ = page_rows;
        write_row_map_ = write_row_map;

        starts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(starts_gm));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta_gm));
        pipe_.InitBuffer(ub_, 2052 * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;
        auto meta_ub = ub_.GetWithOffset<int32_t>(2052, 0);
        const bool use_ub_burst = (rows_ <= 256);
        int32_t total = 0;

        for (int32_t row = 0; row < rows_; ++row) {
            const int32_t begin = starts_.GetValue(row);
            const int32_t end = starts_.GetValue(row + 1);
            const bool valid = (begin >= 0) && (end <= tokens_) && (end > begin) && (end - begin <= 4);
            const int32_t map_off = (rows_ + 1 + row) * 4;
            if (valid) {
                const int32_t page = slots_.GetValue(row * index_stride_);
                const int32_t c = page < 0 ? 0 : (page > pages_ - 1 ? pages_ - 1 : page);
                const int32_t clamped = c * page_rows_;
                const int32_t m_off = (1 + total) * 4;
                if (use_ub_burst) {
                    meta_ub.SetValue(m_off + 0, page);
                    meta_ub.SetValue(m_off + 1, clamped);
                    meta_ub.SetValue(m_off + 2, begin);
                    meta_ub.SetValue(m_off + 3, end);
                    if (write_row_map_ != 0) {
                        meta_ub.SetValue(map_off, total);
                    }
                } else {
                    meta_ub.SetValue(0, page);
                    meta_ub.SetValue(1, clamped);
                    meta_ub.SetValue(2, begin);
                    meta_ub.SetValue(3, end);
                    SetFlag<HardEvent::S_MTE3>(0);
                    WaitFlag<HardEvent::S_MTE3>(0);
                    DataCopyExtParams p = {1, static_cast<uint32_t>(4 * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(meta_[m_off], meta_ub[0], p);
                    SetFlag<HardEvent::MTE3_S>(0);
                    WaitFlag<HardEvent::MTE3_S>(0);
                    if (write_row_map_ != 0) {
                        meta_ub.SetValue(0, total);
                        SetFlag<HardEvent::S_MTE3>(0);
                        WaitFlag<HardEvent::S_MTE3>(0);
                        DataCopyExtParams pm = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
                        DataCopyPad(meta_[map_off], meta_ub[0], pm);
                        SetFlag<HardEvent::MTE3_S>(0);
                        WaitFlag<HardEvent::MTE3_S>(0);
                    }
                }
                ++total;
            } else if (write_row_map_ != 0) {
                if (use_ub_burst) {
                    meta_ub.SetValue(map_off, -1);
                } else {
                    meta_ub.SetValue(0, -1);
                    SetFlag<HardEvent::S_MTE3>(0);
                    WaitFlag<HardEvent::S_MTE3>(0);
                    DataCopyExtParams pm = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(meta_[map_off], meta_ub[0], pm);
                    SetFlag<HardEvent::MTE3_S>(0);
                    WaitFlag<HardEvent::MTE3_S>(0);
                }
            }
        }
        meta_ub.SetValue(0, total);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        if (use_ub_burst) {
            const int32_t out_elems = (write_row_map_ != 0 ? (2 * rows_ + 1) : (rows_ + 1)) * 4;
            DataCopyExtParams p = {1, static_cast<uint32_t>(out_elems * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(meta_[0], meta_ub[0], p);
        } else {
            DataCopyExtParams p = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(meta_[0], meta_ub[0], p);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<int32_t> starts_;
    AscendC::GlobalTensor<int32_t> slots_;
    AscendC::GlobalTensor<int32_t> meta_;
    int32_t tokens_{0};
    int32_t rows_{0};
    int32_t index_stride_{1};
    int32_t pages_{0};
    int32_t page_rows_{0};
    int32_t write_row_map_{0};
};

class GdnRecoverSSMPackVerifyKernel {
public:
    __aicore__ inline GdnRecoverSSMPackVerifyKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR a_gm, GM_ADDR b_gm,
        GM_ADDR alog_gm, GM_ADDR bias_gm, GM_ADDR meta_gm, GM_ADDR packed_gm, GM_ADDR gates_gm,
        int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
        int32_t precomputed_exp, int32_t alog_bf16, int32_t bias_bf16)
    {
        q_stride_ = q_stride;
        k_stride_ = k_stride;
        a_stride_ = a_stride;
        b_stride_ = b_stride;
        precomputed_exp_ = (precomputed_exp != 0);
        alog_bf16_ = (alog_bf16 != 0);
        bias_bf16_ = (bias_bf16 != 0);

        q_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_gm));
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
        alog_f32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog_gm));
        alog_bf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(alog_gm));
        bias_f32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_gm));
        bias_bf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias_gm));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta_gm));
        packed_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed_gm));
        gates_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gates_gm));

        pipe_.InitBuffer(ub_, 16 * 1024);
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        auto qk_bf = ub_.GetWithOffset<bfloat16_t>(1024, 0);
        auto qk_fp = ub_.GetWithOffset<float>(1024, 2048);
        auto reduce_tmp = ub_.GetWithOffset<float>(128, 6144);
        auto norm_tmp = ub_.GetWithOffset<float>(64, 6656);
        auto ab_bf = ub_.GetWithOffset<bfloat16_t>(128, 6912);
        auto ab_fp = ub_.GetWithOffset<float>(128, 7168);
        auto a_vec = ub_.GetWithOffset<float>(16, 7680);
        auto b_vec = ub_.GetWithOffset<float>(16, 7744);
        auto alog_vec = ub_.GetWithOffset<float>(16, 7808);
        auto bias_vec = ub_.GetWithOffset<float>(16, 7872);
        auto x_vec = ub_.GetWithOffset<float>(16, 7936);
        auto sp_vec = ub_.GetWithOffset<float>(16, 8000);
        auto gates_ub = ub_.GetWithOffset<float>(48, 8064);
        auto alog_ub = ub_.GetWithOffset<float>(32, 8256);
        auto bias_ub = ub_.GetWithOffset<float>(32, 8384);

        const int32_t vid = GetBlockIdx();
        const int32_t block_num = GetBlockNum();
        const int32_t total_jobs = meta_.GetValue(0) * 8;

        if (vid < total_jobs) {
            Duplicate(alog_ub, 0.0f, 32);
            Duplicate(bias_ub, 0.0f, 32);
            Duplicate(ab_bf, static_cast<bfloat16_t>(0.0f), 64);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);

            if (alog_bf16_) {
                DataCopyPad(ab_bf[0], alog_bf_[0], DataCopyExtParams{1, 24 * sizeof(bfloat16_t), 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            } else {
                DataCopyPad(alog_ub, alog_f32_[0], DataCopyExtParams{1, 24 * sizeof(float), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            if (bias_bf16_) {
                DataCopyPad(ab_bf[32], bias_bf_[0], DataCopyExtParams{1, 24 * sizeof(bfloat16_t), 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            } else {
                DataCopyPad(bias_ub, bias_f32_[0], DataCopyExtParams{1, 24 * sizeof(float), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            if (alog_bf16_) {
                Cast(alog_ub, ab_bf[0], RoundMode::CAST_NONE, 32);
            }
            if (bias_bf16_) {
                Cast(bias_ub, ab_bf[32], RoundMode::CAST_NONE, 32);
            }
            PipeBarrier<PIPE_V>();
            if (!precomputed_exp_) {
                Exp(alog_ub, alog_ub, 32);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }

        for (int32_t job = vid; job < total_jobs; job += block_num) {
            const int32_t compact_row = job / 8;
            const int32_t head = job % 8;
            const int32_t m_off = (1 + compact_row) * 4;
            const int32_t begin = meta_.GetValue(m_off + 2);
            const int32_t end = meta_.GetValue(m_off + 3);
            const int32_t count = end - begin;

            Duplicate(qk_bf, static_cast<bfloat16_t>(0.0f), 1024);
            Duplicate(ab_bf, static_cast<bfloat16_t>(0.0f), 128);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);

            DataCopyPad(
                qk_bf[0],
                k_[static_cast<int64_t>(begin) * k_stride_ + head * 128],
                DataCopyExtParams{
                    static_cast<uint16_t>(count),
                    static_cast<uint32_t>(128 * sizeof(bfloat16_t)),
                    static_cast<uint32_t>((k_stride_ - 128) * sizeof(bfloat16_t)),
                    0,
                    0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            DataCopyPad(
                qk_bf[512],
                q_[static_cast<int64_t>(begin) * q_stride_ + head * 128],
                DataCopyExtParams{
                    static_cast<uint16_t>(count),
                    static_cast<uint32_t>(128 * sizeof(bfloat16_t)),
                    static_cast<uint32_t>((q_stride_ - 128) * sizeof(bfloat16_t)),
                    0,
                    0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            for (int32_t t = 0; t < count; ++t) {
                DataCopyPad(
                    ab_bf[t * 16],
                    a_[static_cast<int64_t>(begin + t) * a_stride_ + head * 3],
                    DataCopyExtParams{1, 3 * sizeof(bfloat16_t), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    ab_bf[64 + t * 16],
                    b_[static_cast<int64_t>(begin + t) * b_stride_ + head * 3],
                    DataCopyExtParams{1, 3 * sizeof(bfloat16_t), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopyPad(
                packed_[static_cast<int64_t>(job) * 1024],
                qk_bf,
                DataCopyExtParams{1, 1024 * sizeof(bfloat16_t), 0, 0, 0});

            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(qk_fp, qk_bf, RoundMode::CAST_NONE, 1024);
            Cast(ab_fp, ab_bf, RoundMode::CAST_NONE, 128);
            PipeBarrier<PIPE_V>();
            Mul(qk_fp, qk_fp, qk_fp, 1024);
            PipeBarrier<PIPE_V>();
            for (int32_t p = 0; p < 8; ++p) {
                ReduceSum(norm_tmp[p * 8], qk_fp[p * 128], reduce_tmp, 128);
                PipeBarrier<PIPE_V>();
            }
            Adds(norm_tmp, norm_tmp, 1e-6f, 64);
            PipeBarrier<PIPE_V>();
            Sqrt(norm_tmp, norm_tmp, 64);
            Duplicate(reduce_tmp, 1.0f, 64);
            PipeBarrier<PIPE_V>();
            Div(norm_tmp, reduce_tmp, norm_tmp, 64);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            for (int32_t t = 0; t < 4; ++t) {
                for (int32_t l = 0; l < 4; ++l) {
                    const int32_t idx = t * 4 + l;
                    const bool act = (t < count) && (l < 3);
                    a_vec.SetValue(idx, act ? ab_fp.GetValue(t * 16 + l) : 0.0f);
                    b_vec.SetValue(idx, act ? ab_fp.GetValue(64 + t * 16 + l) : 0.0f);
                    alog_vec.SetValue(idx, (l < 3) ? alog_ub.GetValue(head * 3 + l) : 1.0f);
                    bias_vec.SetValue(idx, (l < 3) ? bias_ub.GetValue(head * 3 + l) : 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);

            Add(x_vec, a_vec, bias_vec, 16);
            PipeBarrier<PIPE_V>();
            Mins(sp_vec, x_vec, 20.0f, 16);
            PipeBarrier<PIPE_V>();
            Exp(sp_vec, sp_vec, 16);
            PipeBarrier<PIPE_V>();
            Adds(sp_vec, sp_vec, 1.0f, 16);
            PipeBarrier<PIPE_V>();
            Ln(sp_vec, sp_vec, 16);
            PipeBarrier<PIPE_V>();
            Max(sp_vec, sp_vec, x_vec, 16);
            PipeBarrier<PIPE_V>();
            Mul(sp_vec, sp_vec, alog_vec, 16);
            PipeBarrier<PIPE_V>();
            Muls(sp_vec, sp_vec, -1.0f, 16);
            PipeBarrier<PIPE_V>();
            Exp(gates_ub[0], sp_vec, 16);

            Muls(b_vec, b_vec, -1.0f, 16);
            PipeBarrier<PIPE_V>();
            Exp(b_vec, b_vec, 16);
            PipeBarrier<PIPE_V>();
            Adds(b_vec, b_vec, 1.0f, 16);
            PipeBarrier<PIPE_V>();
            Duplicate(x_vec, 1.0f, 16);
            PipeBarrier<PIPE_V>();
            Div(gates_ub[16], x_vec, b_vec, 16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            for (int32_t p = 0; p < 8; ++p) {
                gates_ub.SetValue(32 + p, norm_tmp.GetValue(p * 8));
            }
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyPad(
                gates_[static_cast<int64_t>(job) * 48],
                gates_ub,
                DataCopyExtParams{1, 48 * sizeof(float), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<bfloat16_t> q_, k_, a_, b_, alog_bf_, bias_bf_, packed_;
    AscendC::GlobalTensor<float> alog_f32_, bias_f32_, gates_;
    AscendC::GlobalTensor<int32_t> meta_;
    int32_t q_stride_{0}, k_stride_{0}, a_stride_{0}, b_stride_{0};
    bool precomputed_exp_{false}, alog_bf16_{false}, bias_bf16_{false};
};

extern "C" __global__ __aicore__ void gdn_recoverssm_step_meta_kernel(
    GM_ADDR starts, GM_ADDR slots, GM_ADDR meta,
    int32_t tokens, int32_t rows, int32_t index_stride,
    int32_t pages, int32_t page_rows, int32_t write_row_map)
{
    GdnRecoverSSMStepMetaKernel op;
    op.Init(starts, slots, meta, tokens, rows, index_stride, pages, page_rows, write_row_map);
    op.Process();
}

extern "C" __global__ __aicore__ void gdn_recoverssm_pack_verify_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR a, GM_ADDR b, GM_ADDR alog, GM_ADDR bias,
    GM_ADDR meta, GM_ADDR packed, GM_ADDR gates,
    int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
    int32_t precomputed_exp, int32_t alog_bf16, int32_t bias_bf16)
{
    GdnRecoverSSMPackVerifyKernel op;
    op.Init(q, k, a, b, alog, bias, meta, packed, gates,
            q_stride, k_stride, a_stride, b_stride, precomputed_exp, alog_bf16, bias_bf16);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_step_meta_impl(
    void* stream, void* starts, void* slots, void* meta,
    int32_t tokens, int32_t rows, int32_t index_stride,
    int32_t pages, int32_t page_rows, int32_t write_row_map)
{
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    gdn_recoverssm_step_meta_kernel<<<1, nullptr, stream>>>(
        starts, slots, meta, tokens, rows, index_stride, pages, page_rows, write_row_map);
#endif
}

extern void gdn_recoverssm_pack_verify_impl(
    void* stream, void* q, void* k, void* a, void* b, void* alog, void* bias,
    void* meta, void* packed, void* gates,
    int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
    bool precomputed_exp, bool alog_bf16, bool bias_bf16, uint32_t block_dim)
{
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    gdn_recoverssm_pack_verify_kernel<<<block_dim, nullptr, stream>>>(
        q, k, a, b, alog, bias, meta, packed, gates,
        q_stride, k_stride, a_stride, b_stride,
        precomputed_exp ? 1 : 0, alog_bf16 ? 1 : 0, bias_bf16 ? 1 : 0);
#endif
}

}  // namespace vllm_ascend
