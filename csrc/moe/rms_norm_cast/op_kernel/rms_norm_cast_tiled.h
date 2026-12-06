/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_TILED_H
#define VLLM_ASCEND_RMS_NORM_CAST_TILED_H

#include "rms_norm_cast.h"

namespace RmsNormCast {
using namespace AscendC;

// Two-pass FP32 RMSNorm for hidden dimensions larger than UB capacity.
// Pass 1: per-tile tree reduction plus cross-tile Neumaier compensation.
// Pass 2: reload tile, normalize and write output with RNE/float store.
template <typename T>
class KernelRmsNormCastTiled {
public:
    __aicore__ inline explicit KernelRmsNormCastTiled(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                GM_ADDR y_fp32, const RmsNormCastTilingData* tiling)
    {
        num_row_ = tiling->num_row;
        num_col_ = tiling->num_col;
        tile_len_ = tiling->tile_length;
        rows_per_core_ = tiling->rows_per_core;
        inv_num_col_ = tiling->inv_num_col;
        epsilon_ = tiling->epsilon;
        rsqrt_mode_ = tiling->rsqrt_mode;
        write_fp32_ = tiling->write_fp32 != 0;
        // The tiled kernel already widens every tile to FP32 and scales by gamma
        // in FP32, so it satisfies compute_fp32 by construction and does not need
        // to read the flag: half/bfloat16 input reaching this kernel (tiling keys
        // 6/7) is exactly the "compute in FP32, round only the output" contract.
        block_idx_ = GetBlockIdx();
        row_begin_ = block_idx_ * rows_per_core_;
        row_end_ = Min(num_row_, row_begin_ + rows_per_core_);

        x_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x),
                              static_cast<uint64_t>(num_row_) * num_col_);
        gamma_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gamma), num_col_);
        y_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y),
                              static_cast<uint64_t>(num_row_) * num_col_);
        y_fp32_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_fp32),
                                   static_cast<uint64_t>(num_row_) * num_col_);
        pipe_->InitBuffer(x_que_, 1, tile_len_ * sizeof(T));
        pipe_->InitBuffer(gamma_que_, 1, tile_len_ * sizeof(T));
        pipe_->InitBuffer(y_que_, 1, tile_len_ * sizeof(T));
        pipe_->InitBuffer(x32_buf_, tile_len_ * sizeof(float));
        pipe_->InitBuffer(sq_buf_, tile_len_ * sizeof(float));
        pipe_->InitBuffer(g32_buf_, tile_len_ * sizeof(float));
        pipe_->InitBuffer(tmp_buf_, tile_len_ * sizeof(float));
        pipe_->InitBuffer(reduce_buf_, NUM_PER_REP_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (row_begin_ >= num_row_) return;
        for (uint32_t row = row_begin_; row < row_end_; ++row) {
            volatile float global_sum = 0.0f;
            volatile float global_comp = 0.0f;
            const uint64_t row_base = static_cast<uint64_t>(row) * num_col_;

            // Pass 1: FP32 squares with in-tile tree + cross-tile Neumaier.
            for (uint32_t off = 0; off < num_col_; off += tile_len_) {
                const uint32_t n = Min(tile_len_, num_col_ - off);
                auto xl = x_que_.AllocTensor<T>();
                AscendC::DataCopyExtParams cp{
                    1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                AscendC::DataCopyPad(xl, x_gm_[row_base + off], cp, pad);
                x_que_.EnQue(xl);
                xl = x_que_.DeQue<T>();
                auto x32b = x32_buf_.Get<float>();
                auto& x32 = AsF32(xl, x32b, n);
                auto sq = sq_buf_.Get<float>();
                auto reduce = reduce_buf_.Get<float>();
                AscendC::Mul(sq, x32, x32, n);
                AscendC::PipeBarrier<PIPE_V>();
                const float tile_sum = TileSquareSum(sq, reduce, n);
                const float t = global_sum + tile_sum;
                const float a = global_sum >= 0.0f ? global_sum : -global_sum;
                const float b = tile_sum >= 0.0f ? tile_sum : -tile_sum;
                global_comp += (a >= b) ? ((global_sum - t) + tile_sum)
                                        : ((tile_sum - t) + global_sum);
                global_sum = t;
                x_que_.FreeTensor(xl);
            }
            const float variance = (global_sum + global_comp) * inv_num_col_;
            // The tiled FP32 path always uses the correctly-rounded rsqrt.
            const float rstd = CorrectRsqrt(variance + epsilon_);

            // Pass 2: reload tile, normalize, scale and write outputs.
            for (uint32_t off = 0; off < num_col_; off += tile_len_) {
                const uint32_t n = Min(tile_len_, num_col_ - off);
                auto xl = x_que_.AllocTensor<T>();
                auto gl = gamma_que_.AllocTensor<T>();
                AscendC::DataCopyExtParams cp{
                    1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
                AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                AscendC::DataCopyPad(xl, x_gm_[row_base + off], cp, pad);
                AscendC::DataCopyPad(gl, gamma_gm_[off], cp, pad);
                x_que_.EnQue(xl);
                gamma_que_.EnQue(gl);
                xl = x_que_.DeQue<T>();
                gl = gamma_que_.DeQue<T>();
                auto x32b = x32_buf_.Get<float>();
                auto g32b = g32_buf_.Get<float>();
                auto& x32 = AsF32(xl, x32b, n);
                auto& g32 = AsF32(gl, g32b, n);
                auto tmp = tmp_buf_.Get<float>();
                AscendC::Muls(tmp, x32, rstd, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmp, tmp, g32, n);
                AscendC::PipeBarrier<PIPE_V>();
                auto yl = y_que_.AllocTensor<T>();
                if constexpr (IsSame<T, float>::value) {
                    AscendC::DataCopy(yl, tmp, n);
                } else {
                    AscendC::Cast(yl, tmp, AscendC::RoundMode::CAST_RINT, n);
                }
                AscendC::PipeBarrier<PIPE_V>();
                y_que_.EnQue(yl);
                yl = y_que_.DeQue<T>();
                event_t v_to_mte3 = static_cast<event_t>(
                    pipe_->FetchEventID(HardEvent::V_MTE3));
                AscendC::SetFlag<HardEvent::V_MTE3>(v_to_mte3);
                AscendC::WaitFlag<HardEvent::V_MTE3>(v_to_mte3);
                AscendC::DataCopyPad(y_gm_[row_base + off], yl, cp);
                if (write_fp32_) {
                    AscendC::DataCopyExtParams cp32{
                        1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                    if constexpr (IsSame<T, float>::value) {
                        AscendC::DataCopyPad(y_fp32_gm_[row_base + off], yl, cp32);
                    } else {
                        AscendC::DataCopyPad(y_fp32_gm_[row_base + off], tmp, cp32);
                    }
                }
                event_t mte3_to_mte2 = static_cast<event_t>(
                    pipe_->FetchEventID(HardEvent::MTE3_MTE2));
                AscendC::SetFlag<HardEvent::MTE3_MTE2>(mte3_to_mte2);
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(mte3_to_mte2);
                y_que_.FreeTensor(yl);
                x_que_.FreeTensor(xl);
                gamma_que_.FreeTensor(gl);
            }
        }
    }

private:
    __aicore__ inline AscendC::LocalTensor<float>& AsF32(
        AscendC::LocalTensor<T>& src, AscendC::LocalTensor<float>& buf, uint32_t n)
    {
        if constexpr (IsSame<T, float>::value) {
            return reinterpret_cast<AscendC::LocalTensor<float>&>(src);
        } else {
            AscendC::Cast(buf, src, AscendC::RoundMode::CAST_NONE, n);
            AscendC::PipeBarrier<PIPE_V>();
            return buf;
        }
    }

    __aicore__ inline float TileSquareSum(
        AscendC::LocalTensor<float>& sq,
        AscendC::LocalTensor<float>& reduce, uint32_t count)
    {
        float sum = 0.0f;
        float comp = 0.0f;
        AscendC::SetMaskCount();
        for (uint32_t off = 0; off < count; off += NUM_PER_REP_FP32) {
            const uint32_t n = Min(static_cast<uint32_t>(NUM_PER_REP_FP32), count - off);
            AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(n);
            AscendC::WholeReduceSum<float, false>(reduce, sq[off],
                AscendC::MASK_PLACEHOLDER, 1, 1, 1, 8);
            // Same discipline as the whole-row kernels: the V_S event (not
            // just a pipe barrier) must precede the scalar read of the
            // single-lane update on dav-2201.
            event_t v_to_s = static_cast<event_t>(
                pipe_->FetchEventID(HardEvent::V_S));
            AscendC::SetFlag<HardEvent::V_S>(v_to_s);
            AscendC::WaitFlag<HardEvent::V_S>(v_to_s);
            const float v = reduce.GetValue(0);
            const float y = v - comp;
            const float t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
        return sum + comp;
    }

    TPipe* pipe_;
    TQue<TPosition::VECIN, 1> x_que_, gamma_que_;
    TQue<TPosition::VECOUT, 1> y_que_;
    TBuf<TPosition::VECCALC> x32_buf_, sq_buf_, g32_buf_, tmp_buf_, reduce_buf_;
    GlobalTensor<T> x_gm_, gamma_gm_, y_gm_;
    GlobalTensor<float> y_fp32_gm_;
    uint32_t num_row_ = 0, num_col_ = 0, tile_len_ = 0, rows_per_core_ = 0;
    uint32_t block_idx_ = 0, row_begin_ = 0, row_end_ = 0;
    float inv_num_col_ = 0.0f, epsilon_ = 1e-6f;
    int32_t rsqrt_mode_ = 0;
    int32_t write_fp32_ = 0;
};
}  // namespace RmsNormCast
#endif
