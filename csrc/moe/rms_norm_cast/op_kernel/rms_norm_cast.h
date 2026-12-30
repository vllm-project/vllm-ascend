/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_KERNEL_H
#define VLLM_ASCEND_RMS_NORM_CAST_KERNEL_H

#include "rms_norm_cast_base.h"

using namespace AscendC;
using namespace RmsNormCast;

namespace RmsNormCast {
// Normalize a complete FP32 row in place. The caller owns both scratch tensors.
__aicore__ inline void NormalizeRow(LocalTensor<float> x_fp32, LocalTensor<float> work, LocalTensor<float> reduce,
                                  uint32_t numCols, float invNumCols, float epsilon)
{
    Mul(work, x_fp32, x_fp32, numCols);
    PipeBarrier<PIPE_V>();
    Muls(work, work, invNumCols, numCols);
    PipeBarrier<PIPE_V>();
    ReduceSumCustom(work, work, reduce, numCols);
    PipeBarrier<PIPE_V>();
    Adds(work, work, epsilon, 1);
    PipeBarrier<PIPE_V>();
    Sqrt(work, work, 1);
    Duplicate(reduce, 1.0f, 1);
    PipeBarrier<PIPE_V>();
    Div(work, reduce, work, 1);
    PipeBarrier<PIPE_V>();

    event_t vector_to_scalar = static_cast<event_t>(
        GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(vector_to_scalar);
    WaitFlag<HardEvent::V_S>(vector_to_scalar);
    const float rstd = work.GetValue(0);
    event_t scalar_to_vector = static_cast<event_t>(
        GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(scalar_to_vector);
    WaitFlag<HardEvent::S_V>(scalar_to_vector);

    Muls(x_fp32, x_fp32, rstd, numCols);
    PipeBarrier<PIPE_V>();
}
}  // namespace RmsNormCast

template <typename T, bool WriteFp32 = true>
class KernelRmsNormCast {
public:
    __aicore__ inline explicit KernelRmsNormCast(TPipe* pipe) : pipe_(pipe) {}

    template <typename TilingData>
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR y_fp32, const TilingData* tiling)
    {
        Init(x, gamma, y, y_fp32, tiling->num_row, tiling->num_col, tiling->num_col_aligned,
             tiling->rows_per_core, tiling->inv_num_col, tiling->epsilon);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR y_fp32, uint32_t numRows,
                               uint32_t numCols, uint32_t alignedCols, uint32_t rowsPerCore,
                               float invNumCols, float epsilon)
    {
        num_row_ = numRows;
        num_col_ = numCols;
        num_col_aligned_ = alignedCols;
        rows_per_core_ = rowsPerCore;
        inv_num_col_ = invNumCols;
        epsilon_ = epsilon;
        block_idx_ = GetBlockIdx();
        const uint32_t row_begin = block_idx_ * rows_per_core_;
        row_end_ = Min(num_row_, row_begin + rows_per_core_);
        row_begin_ = row_begin;

        x_gm_.SetGlobalBuffer((__gm__ T*)x, num_row_ * num_col_);
        gamma_gm_.SetGlobalBuffer((__gm__ T*)gamma, num_col_);
        y_gm_.SetGlobalBuffer((__gm__ T*)y, num_row_ * num_col_);
        if constexpr (WriteFp32) {
            y_fp32_gm_.SetGlobalBuffer((__gm__ float*)y_fp32, num_row_ * num_col_);
        }

        // Two input/output slots and one FP32 gamma, activation and work row.
        constexpr uint32_t bytesPerCol = 4 * sizeof(T) + (WriteFp32 ? 5 : 3) * sizeof(float);
        constexpr uint32_t reduceBytes = NUM_PER_REP_FP32 * sizeof(float);
        double_buffer_ = !IsSame<T, half>::value && row_end_ > row_begin_ + 1 &&
            num_col_aligned_ * bytesPerCol + reduceBytes <= TOTAL_UB_SIZE;
        if (double_buffer_) {
            pipe_->InitBuffer(input_queue_, 2, num_col_aligned_ * sizeof(T));
            pipe_->InitBuffer(output_queue_, 2, num_col_aligned_ * sizeof(T));
            if constexpr (WriteFp32) {
                pipe_->InitBuffer(fp32_queue_, 2, num_col_aligned_ * sizeof(float));
            }
            pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(float));
        } else {
            pipe_->InitBuffer(x_buf_, num_col_aligned_ * sizeof(T));
            pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(T));
        }
        pipe_->InitBuffer(fp32_buf_, num_col_aligned_ * sizeof(float));
        pipe_->InitBuffer(work_buf_, num_col_aligned_ * sizeof(float));
        pipe_->InitBuffer(reduce_buf_, NUM_PER_REP_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (row_begin_ >= num_row_) {
            return;
        }
        if (double_buffer_) {
            ProcessBuffered();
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
    __aicore__ inline void LoadInput(const GlobalTensor<T> &src)
    {
        auto input = input_queue_.AllocTensor<T>();
        DataCopyCustom<T>(input, src, num_col_);
        input_queue_.EnQue(input);
    }

    __aicore__ inline void ProcessBuffered()
    {
        // Reuse an input slot for gamma before prefetching activation rows.
        LoadInput(gamma_gm_);
        auto gamma = input_queue_.DeQue<T>();
        auto gammaFp32 = gamma_buf_.Get<float>();
        Cast(gammaFp32, gamma, RoundMode::CAST_NONE, num_col_);
        PipeBarrier<PIPE_V>();
        input_queue_.FreeTensor(gamma);

        auto xFp32 = fp32_buf_.Get<float>();
        auto work = work_buf_.Get<float>();
        LoadInput(x_gm_[row_begin_ * num_col_]);
        for (uint32_t row = row_begin_; row < row_end_; ++row) {
            const uint32_t offset = row * num_col_;
            if (row + 1 < row_end_) {
                LoadInput(x_gm_[offset + num_col_]);
            }
            auto input = input_queue_.DeQue<T>();
            Cast(xFp32, input, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            input_queue_.FreeTensor(input);

            NormalizeRow(xFp32, work, reduce_buf_.Get<float>(), num_col_, inv_num_col_, epsilon_);
            Mul(xFp32, xFp32, gammaFp32, num_col_);
            PipeBarrier<PIPE_V>();
            auto y = output_queue_.AllocTensor<T>();
            Cast(y, xFp32, RoundMode::CAST_RINT, num_col_);
            PipeBarrier<PIPE_V>();
            if constexpr (WriteFp32) {
                // Widen the rounded BF16 result to match the router's Tensor.float().
                auto router = fp32_queue_.AllocTensor<float>();
                Cast(router, y, RoundMode::CAST_NONE, num_col_);
                PipeBarrier<PIPE_V>();
                fp32_queue_.EnQue(router);
            }
            output_queue_.EnQue(y);
            auto output = output_queue_.DeQue<T>();
            DataCopyCustom<T>(y_gm_[offset], output, num_col_);
            output_queue_.FreeTensor(output);
            if constexpr (WriteFp32) {
                auto router = fp32_queue_.DeQue<float>();
                DataCopyCustom<float>(y_fp32_gm_[offset], router, num_col_);
                fp32_queue_.FreeTensor(router);
            }
        }
    }

    __aicore__ inline void ProcessRow(uint32_t row,
                                      LocalTensor<T>& gamma_local)
    {
        LocalTensor<T> x_local = x_buf_.Get<T>();
        LocalTensor<float> x_fp32 = fp32_buf_.Get<float>();
        LocalTensor<float> work = work_buf_.Get<float>();
        const uint32_t offset = row * num_col_;

        DataCopyCustom<T>(x_local, x_gm_[offset], num_col_);
        event_t x_ready = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(x_ready);
        WaitFlag<HardEvent::MTE2_V>(x_ready);
        Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
        PipeBarrier<PIPE_V>();
        NormalizeRow(x_fp32, work, reduce_buf_.Get<float>(), num_col_, inv_num_col_, epsilon_);
        if constexpr (IsSame<T, half>::value) {
            Cast(x_local, x_fp32, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(x_local, x_local, gamma_local, num_col_);
        } else {
            Cast(work, gamma_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(x_fp32, x_fp32, work, num_col_);
            PipeBarrier<PIPE_V>();
            Cast(x_local, x_fp32, RoundMode::CAST_RINT, num_col_);
        }
        PipeBarrier<PIPE_V>();

        if constexpr (WriteFp32) {
            // Match RMSNorm followed by Tensor.float() for MoE routing.
            Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
        }
        event_t output_ready = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(output_ready);
        WaitFlag<HardEvent::V_MTE3>(output_ready);
        DataCopyCustom<T>(y_gm_[offset], x_local, num_col_);
        if constexpr (WriteFp32) {
            DataCopyCustom<float>(y_fp32_gm_[offset], x_fp32, num_col_);
        }
        event_t output_done = static_cast<event_t>(
            GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(output_done);
        WaitFlag<HardEvent::MTE3_MTE2>(output_done);
    }

    TPipe* pipe_;
    bool double_buffer_;
    TQue<QuePosition::VECIN, 2> input_queue_;
    TQue<QuePosition::VECOUT, 1> output_queue_;
    TQue<QuePosition::VECOUT, 1> fp32_queue_;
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
};
#endif
