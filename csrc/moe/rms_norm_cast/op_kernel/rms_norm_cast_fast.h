/**
 * Fast one-pass FP32 RMSNormCast epilogue.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_FAST_H
#define VLLM_ASCEND_RMS_NORM_CAST_FAST_H

#include "rms_norm_cast_base.h"

namespace RmsNormCast {

// One-pass whole-row epilogue for a float32 input with hidden % 64 == 0 that fits
// UB. Under those conditions ReduceSumCustom has no tail block and this path is
// numerically equivalent to the verified key-2 kernel, with one fewer GM read pass
// and no redundant float->float Cast.
//
// Float32 input only: the b16 arithmetic below is the historical low-precision
// layout and is not re-templated for `half`. A half-precision input that asks for
// FP32 arithmetic is served by the whole-row kernel (keys 1/3) or, above the UB
// ceiling, by the tiled kernel (keys 6/7) -- see rms_norm_cast_tiling.cpp.
template <typename T>
class KernelRmsNormCastFast {
public:
    static_assert(IsSame<T, float>::value,
                  "KernelRmsNormCastFast is float32-input only (see the comment above)");

    __aicore__ inline explicit KernelRmsNormCastFast(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                GM_ADDR y_fp32, const RmsNormCastTilingData* tiling)
    {
        num_row_ = tiling->num_row;
        num_col_ = tiling->num_col;
        num_col_aligned_ = tiling->num_col_aligned;
        rows_per_core_ = tiling->rows_per_core;
        inv_num_col_ = tiling->inv_num_col;
        epsilon_ = tiling->epsilon;
        rsqrt_mode_ = tiling->rsqrt_mode;
        write_fp32_ = tiling->write_fp32 != 0;
        const uint32_t row_begin = GetBlockIdx() * rows_per_core_;
        row_begin_ = row_begin;
        row_end_ = Min(num_row_, row_begin + rows_per_core_);

        x_gm_.SetGlobalBuffer((__gm__ T*)x, (uint64_t)num_row_ * num_col_);
        gamma_gm_.SetGlobalBuffer((__gm__ T*)gamma, num_col_);
        y_gm_.SetGlobalBuffer((__gm__ T*)y, (uint64_t)num_row_ * num_col_);
        y_fp32_gm_.SetGlobalBuffer((__gm__ float*)y_fp32,
                                   (uint64_t)num_row_ * num_col_);
        pipe_->InitBuffer(x_buf_, num_col_aligned_ * sizeof(T));
        pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(T));
        // Unused for a float32 input, which views x_buf_ as float in place.
        if constexpr (!IsSame<T, float>::value) {
            pipe_->InitBuffer(fp32_buf_, num_col_aligned_ * sizeof(float));
        }
        pipe_->InitBuffer(work_buf_, num_col_aligned_ * sizeof(float));
        pipe_->InitBuffer(reduce_buf_, NUM_PER_REP_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (row_begin_ >= num_row_) return;
        LocalTensor<T> gamma_local = gamma_buf_.Get<T>();
        DataCopy(gamma_local, gamma_gm_, num_col_);
        event_t gamma_ready = static_cast<event_t>(
            pipe_->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(gamma_ready);
        WaitFlag<HardEvent::MTE2_V>(gamma_ready);
        for (uint32_t row = row_begin_; row < row_end_; ++row) {
            ProcessRow(row, gamma_local);
        }
    }

private:
    __aicore__ inline void ProcessRow(uint32_t row, LocalTensor<T>& gamma_local)
    {
        LocalTensor<T> x_local = x_buf_.Get<T>();
        LocalTensor<float> work = work_buf_.Get<float>();
        LocalTensor<float> reduce = reduce_buf_.Get<float>();
        const uint32_t offset = row * num_col_;

        DataCopy(x_local, x_gm_[offset], num_col_);
        event_t x_ready = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(x_ready);
        WaitFlag<HardEvent::MTE2_V>(x_ready);

        LocalTensor<float> x_fp32;
        if constexpr (IsSame<T, float>::value) {
            // No Cast: float -> float Cast is not identity on dav-2201.
            x_fp32 = reinterpret_cast<LocalTensor<float>&>(x_local);
        } else {
            x_fp32 = fp32_buf_.Get<float>();
            Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
        }

        Mul(work, x_fp32, x_fp32, num_col_);
        PipeBarrier<PIPE_V>();
        // Scale every lane before the row reduction. Applying inv_num_col to
        // a single lane after ReduceSumCustom does not reliably update the
        // scalar read by GetValue on dav-2201; the observed rstd was then
        // 1/sqrt(sum(x^2)) instead of 1/mean(x^2).
        Muls(work, work, inv_num_col_, num_col_);
        PipeBarrier<PIPE_V>();
        ReduceSumCustom(work, work, reduce, num_col_);
        Adds(work, work, epsilon_, 1);
        PipeBarrier<PIPE_V>();

        float rstd;
        const bool use_correct_rsqrt = IsSame<T, float>::value ||
                                       rsqrt_mode_ == 1;
        if (!use_correct_rsqrt) {
            Sqrt(work, work, 1);
            Duplicate(reduce, 1.0f, 1);
            PipeBarrier<PIPE_V>();
            Div(work, reduce, work, 1);
            PipeBarrier<PIPE_V>();
        }
        // The V_S event (not just a pipe barrier) must precede the scalar
        // read of the single-lane update on dav-2201. The CR branch reads the
        // raw variance and rounds afterwards, so one V_S site serves both.
        event_t v_to_s = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(v_to_s);
        WaitFlag<HardEvent::V_S>(v_to_s);
        rstd = use_correct_rsqrt ? CorrectRsqrt(work.GetValue(0))
                                 : work.GetValue(0);

        event_t scalar_to_vector = static_cast<event_t>(
            pipe_->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(scalar_to_vector);
        WaitFlag<HardEvent::S_V>(scalar_to_vector);

        Muls(x_fp32, x_fp32, rstd, num_col_);
        PipeBarrier<PIPE_V>();
        if constexpr (IsSame<T, float>::value) {
            Mul(x_fp32, x_fp32, gamma_local, num_col_);
        } else {
            // Historical half-precision route: (x*rstd) is rounded to the input
            // dtype before the gamma multiply. Kept bit-for-bit. This kernel is
            // FP32-input only; FP32 arithmetic on a half-precision input uses the
            // tiled kernel (see the tiling keys in rms_norm_cast_tiling.cpp).
            Cast(x_local, x_fp32, RoundMode::CAST_RINT, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(x_local, x_local, gamma_local, num_col_);
        }
        PipeBarrier<PIPE_V>();

        event_t output_ready = static_cast<event_t>(
            pipe_->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(output_ready);
        WaitFlag<HardEvent::V_MTE3>(output_ready);
        DataCopy(y_gm_[offset], x_local, num_col_);
        if (write_fp32_) {
            if constexpr (IsSame<T, float>::value) {
                DataCopy(y_fp32_gm_[offset], x_fp32, num_col_);
            } else {
                Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
                PipeBarrier<PIPE_V>();
                DataCopy(y_fp32_gm_[offset], x_fp32, num_col_);
            }
        }
        event_t output_done = static_cast<event_t>(
            pipe_->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(output_done);
        WaitFlag<HardEvent::MTE3_MTE2>(output_done);
    }

    TPipe* pipe_;
    TBuf<TPosition::VECCALC> x_buf_, gamma_buf_, fp32_buf_, work_buf_, reduce_buf_;
    GlobalTensor<T> x_gm_, gamma_gm_, y_gm_;
    GlobalTensor<float> y_fp32_gm_;
    uint32_t num_row_ = 0, num_col_ = 0, num_col_aligned_ = 0;
    uint32_t rows_per_core_ = 0, row_begin_ = 0, row_end_ = 0;
    float inv_num_col_ = 0.0f, epsilon_ = 1e-6f;
    int32_t rsqrt_mode_ = 0, write_fp32_ = 0;
};

}  // namespace RmsNormCast
#endif
