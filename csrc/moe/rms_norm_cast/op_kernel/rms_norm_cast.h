/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_KERNEL_H
#define VLLM_ASCEND_RMS_NORM_CAST_KERNEL_H

#include "rms_norm_cast_base.h"

using namespace AscendC;
using namespace RmsNormCast;

// ---- correctly-rounded rsqrt helpers (mode 1) ----
__aicore__ inline float MakePow2(int exponent)
{
    const uint32_t biased = static_cast<uint32_t>(exponent + 127);
    float v;
    *reinterpret_cast<uint32_t*>(&v) = biased << 23;
    return v;
}

__aicore__ inline uint32_t FloatBits(float v)
{
    return *reinterpret_cast<const uint32_t*>(&v);
}

__aicore__ inline float FromBits(uint32_t bits)
{
    float v;
    *reinterpret_cast<uint32_t*>(&v) = bits;
    return v;
}

__aicore__ inline float Absf(float v)
{
    return v < 0.0f ? -v : v;
}

// Dekker two-product error: a*b = p + err, using only FP32 arithmetic.
__aicore__ inline float ProdError(float a, float b, float p)
{
    constexpr float splitter = 4097.0f;
    const float ca = splitter * a;
    const float ah = ca - (ca - a);
    const float al = a - ah;
    const float cb = splitter * b;
    const float bh = cb - (cb - b);
    const float bl = b - bh;
    return ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

__aicore__ inline float Residual(float m, float g)
{
    const float gg = g * g;
    const float e1 = ProdError(g, g, gg);
    const float q = m * gg;
    const float e2 = ProdError(m, gg, q);
    return (1.0f - q) - (m * e1 + e2);
}

__aicore__ inline float RoundCorrect(float m, float g)
{
    const uint32_t bits = FloatBits(g);
    const float r0 = Absf(Residual(m, g));
    const float rd = Absf(Residual(m, FromBits(bits - 1)));
    const float ru = Absf(Residual(m, FromBits(bits + 1)));
    if (rd < r0 && rd <= ru) {
        return FromBits(bits - 1);
    }
    if (ru < r0 && ru < rd) {
        return FromBits(bits + 1);
    }
    return g;
}

// Correctly-rounded 1/sqrt(v) for positive finite FP32 v. Validated on
// 500k samples against a double-precision CPU reference (0 mismatches).
__aicore__ inline float CorrectRsqrt(float v)
{
    if (v <= 0.0f) {
        return v == 0.0f ? 1.0f / v : v;
    }
    const int exp = static_cast<int>((FloatBits(v) >> 23) & 0xFF) - 127;
    const int evenExp = exp & ~1;
    const float m = v * MakePow2(-evenExp);  // m in [1,4)
    float g = (m < 2.0f) ? (1.45f - 0.4f * m) : (0.95f - 0.15f * m);
    for (int i = 0; i < 6; ++i) {
        g = 0.5f * g * (3.0f - m * g * g);
    }
    g = RoundCorrect(m, g);
    g = RoundCorrect(m, g);
    return g * MakePow2(-evenExp / 2);
}

template <typename T>
class KernelRmsNormCast {
public:
    __aicore__ inline explicit KernelRmsNormCast(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                GM_ADDR y_fp32,
                                const RmsNormCastTilingData* tiling)
    {
        num_row_ = tiling->num_row;
        num_col_ = tiling->num_col;
        num_col_aligned_ = tiling->num_col_aligned;
        rows_per_core_ = tiling->rows_per_core;
        inv_num_col_ = tiling->inv_num_col;
        epsilon_ = tiling->epsilon;
        rsqrt_mode_ = tiling->rsqrt_mode;
        write_fp32_ = tiling->write_fp32 != 0;
        // compute_fp32 widens the arithmetic for a low-precision input; the FP32
        // kernel is already FP32 in and out, so the flag is a no-op there.
        compute_fp32_ = tiling->compute_fp32 != 0;
        block_idx_ = GetBlockIdx();
        const uint32_t row_begin = block_idx_ * rows_per_core_;
        row_end_ = Min(num_row_, row_begin + rows_per_core_);
        row_begin_ = row_begin;

        x_gm_.SetGlobalBuffer((__gm__ T*)x, num_row_ * num_col_);
        gamma_gm_.SetGlobalBuffer((__gm__ T*)gamma, num_col_);
        y_gm_.SetGlobalBuffer((__gm__ T*)y, num_row_ * num_col_);
        y_fp32_gm_.SetGlobalBuffer((__gm__ float*)y_fp32,
                                   num_row_ * num_col_);

        pipe_->InitBuffer(x_buf_, num_col_aligned_ * sizeof(T));
        pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(T));
        // Only a half-precision input needs a separate FP32 staging buffer: a
        // float32 input is viewed as float in place (see ProcessRow), which keeps
        // the UB cost at the same 12 bytes per column for every dtype.
        if constexpr (!IsSame<T, float>::value) {
            pipe_->InitBuffer(fp32_buf_, num_col_aligned_ * sizeof(float));
        }
        pipe_->InitBuffer(work_buf_, num_col_aligned_ * sizeof(float));
        pipe_->InitBuffer(reduce_buf_, NUM_PER_REP_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (row_begin_ >= num_row_) {
            return;
        }
        LocalTensor<T> gamma_local = gamma_buf_.Get<T>();
        DataCopyCustom<T>(gamma_local, gamma_gm_, num_col_);
        event_t gamma_ready = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(gamma_ready);
        WaitFlag<HardEvent::MTE2_V>(gamma_ready);

        for (uint32_t row = row_begin_; row < row_end_; ++row) {
            ProcessRow(row, gamma_local);
        }
    }

private:
    __aicore__ inline void ProcessRow(uint32_t row,
                                      LocalTensor<T>& gamma_local)
    {
        LocalTensor<T> x_local = x_buf_.Get<T>();
        LocalTensor<float> work = work_buf_.Get<float>();
        LocalTensor<float> reduce = reduce_buf_.Get<float>();
        const uint32_t offset = row * num_col_;

        DataCopyCustom<T>(x_local, x_gm_[offset], num_col_);
        event_t x_ready = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(x_ready);
        WaitFlag<HardEvent::MTE2_V>(x_ready);
        // Widen before squaring: square and accumulate stay in FP32. A float32
        // input is already FP32, so viewing the same UB buffer as float removes
        // two whole-row copies per row (in and out); the fast kernel does the
        // same, and float->float Cast is not the identity on dav-2201 -- a view
        // is. Both copies are bit-exact identities for float32.
        LocalTensor<float> x_fp32;
        if constexpr (IsSame<T, float>::value) {
            x_fp32 = reinterpret_cast<LocalTensor<float>&>(x_local);
        } else {
            x_fp32 = fp32_buf_.Get<float>();
            Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
        }
        PipeBarrier<PIPE_V>();
        Mul(work, x_fp32, x_fp32, num_col_);
        PipeBarrier<PIPE_V>();
        Muls(work, work, inv_num_col_, num_col_);
        PipeBarrier<PIPE_V>();
        ReduceSumCustom(work, work, reduce, num_col_);
        PipeBarrier<PIPE_V>();
        Adds(work, work, epsilon_, 1);
        PipeBarrier<PIPE_V>();
        float rstd;
        // FP32 arithmetic always uses the correctly-rounded rsqrt helper: that is a
        // float32 input, or a half-precision input routed through compute_fp32.
        // The historical float16/bfloat16 route keeps Sqrt/Div unless rsqrt_mode
        // asks for the correctly-rounded form, so its default output is unchanged.
        const bool use_correct_rsqrt = IsSame<T, float>::value || compute_fp32_ ||
                                       rsqrt_mode_ == 1;
        if (!use_correct_rsqrt) {
            Sqrt(work, work, 1);
            Duplicate(reduce, 1.0f, 1);
            PipeBarrier<PIPE_V>();
            Div(work, reduce, work, 1);
            PipeBarrier<PIPE_V>();
        }

        // Both branches read the reduced lane from the vector pipe. The
        // V_S event (not just a pipe barrier) must precede GetValue on
        // dav-2201, where a scalar read of a single-lane update without the
        // event can observe a stale value. The CR branch deliberately reads
        // the raw variance here and rounds afterwards, so a single GetValue
        // site serves both paths.
        event_t vector_to_scalar = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(vector_to_scalar);
        WaitFlag<HardEvent::V_S>(vector_to_scalar);
        rstd = use_correct_rsqrt ? CorrectRsqrt(work.GetValue(0))
                                 : work.GetValue(0);

        event_t scalar_to_vector = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(scalar_to_vector);
        WaitFlag<HardEvent::S_V>(scalar_to_vector);

        Muls(x_fp32, x_fp32, rstd, num_col_);
        PipeBarrier<PIPE_V>();
        if constexpr (IsSame<T, float>::value) {
            // Keep the exact order (x * rstd) * gamma; do not fuse into FMA.
            Mul(x_fp32, x_fp32, gamma_local, num_col_);
            PipeBarrier<PIPE_V>();
            // FP32 output is the computed value itself and x_fp32 already lives in
            // the x staging buffer, so the store reads it directly. V_MTE3 (not
            // just a pipe barrier) must gate the MTE3 stores, as in the
            // low-precision path below and in the fast kernel.
            event_t output_ready = static_cast<event_t>(
                GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(output_ready);
            WaitFlag<HardEvent::V_MTE3>(output_ready);
            DataCopyCustom<float>(y_gm_[offset], x_fp32, num_col_);
            if (write_fp32_) {
                DataCopyCustom<float>(y_fp32_gm_[offset], x_fp32, num_col_);
            }
            event_t fp32_out_done = static_cast<event_t>(
                GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(fp32_out_done);
            WaitFlag<HardEvent::MTE3_MTE2>(fp32_out_done);
            return;
        }
        if (compute_fp32_) {
            // input fp16 -> compute fp32 -> output fp16. Widen gamma and scale in
            // FP32, so (x * rstd) is never rounded before the gamma multiply --
            // the historical half-precision route rounds there, twice in total,
            // and that is exactly what this path exists to avoid.
            Cast(work, gamma_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(x_fp32, x_fp32, work, num_col_);
            PipeBarrier<PIPE_V>();
            Cast(x_local, x_fp32, RoundMode::CAST_RINT, num_col_);
        } else if constexpr (IsSame<T, half>::value) {
            // Keep the upstream FP16 store semantics bit-for-bit: the historical
            // route rounds (x*rstd) to half before the gamma multiply. Long hidden
            // shapes that need FP32 arithmetic are served by the tiled kernel
            // (see rms_norm_cast_tiling.cpp).
            Cast(x_local, x_fp32, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(x_local, x_local, gamma_local, num_col_);
        } else {
            // BF16 already scales by gamma in FP32, so it rounds only once.
            Cast(work, gamma_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(x_fp32, x_fp32, work, num_col_);
            PipeBarrier<PIPE_V>();
            Cast(x_local, x_fp32, RoundMode::CAST_RINT, num_col_);
        }
        PipeBarrier<PIPE_V>();

        if (!compute_fp32_) {
            // Historical contract: y_fp32 mirrors the already-rounded y, so
            // HashTopK sees exactly the values of RMSNorm followed by .float().
            // With compute_fp32 the arithmetic already ran in FP32 and x_fp32
            // still holds that unrounded result, which is the value worth
            // returning as y_fp32.
            Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
        }
        event_t output_ready = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(output_ready);
        WaitFlag<HardEvent::V_MTE3>(output_ready);
        DataCopyCustom<T>(y_gm_[offset], x_local, num_col_);
        if (write_fp32_) {
            DataCopyCustom<float>(y_fp32_gm_[offset], x_fp32, num_col_);
        }
        event_t output_done = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(output_done);
        WaitFlag<HardEvent::MTE3_MTE2>(output_done);
    }

    TPipe* pipe_;
    TBuf<TPosition::VECCALC> x_buf_;
    TBuf<TPosition::VECCALC> gamma_buf_;
    TBuf<TPosition::VECCALC> fp32_buf_;
    TBuf<TPosition::VECCALC> work_buf_;
    TBuf<TPosition::VECCALC> reduce_buf_;
    GlobalTensor<T> x_gm_;
    GlobalTensor<T> gamma_gm_;
    GlobalTensor<T> y_gm_;
    GlobalTensor<float> y_fp32_gm_;
    uint32_t num_row_;
    uint32_t num_col_;
    uint32_t num_col_aligned_;
    uint32_t rows_per_core_;
    uint32_t row_begin_;
    uint32_t row_end_;
    uint32_t block_idx_;
    float inv_num_col_;
    float epsilon_;
    int32_t rsqrt_mode_;
    int32_t write_fp32_;
    bool compute_fp32_ = false;
};
#endif
