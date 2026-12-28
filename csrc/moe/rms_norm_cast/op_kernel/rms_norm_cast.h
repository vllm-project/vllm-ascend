/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_KERNEL_H
#define VLLM_ASCEND_RMS_NORM_CAST_KERNEL_H

#include "rms_norm_cast_base.h"

using namespace AscendC;
using namespace RmsNormCast;

// Double-buffered (BUFFER_NUM = 2) pipelined kernel for multi-row-per-core
// workloads. Overlaps MTE2/Vector/MTE3 across tiles, hoists BF16 gamma FP32
// conversion out of the row loop, and uses 32B-aligned contiguous DataCopy
// whenever possible. When `CHUNKED_WORK` is true, `work_buf_` is capped at
// 16 KiB (2 * 2048 floats) so wide BF16 hidden sizes such as H = 8192 also
// fit within 192 KiB UB.
template <typename T, bool CHUNKED_WORK = false>
class KernelRmsNormCastDoubleBuf {
public:
    static constexpr uint32_t FOLD_CHUNK = 2048u;
    static constexpr uint32_t REDUCE_SCRATCH_ELEMS = 1024u;  // 4 KiB -> zero folding up to H = 8192
    static constexpr uint32_t RSTD_SLOTS_ELEMS = 64u;        // 8 * 32B-aligned scalar slots

    __aicore__ inline explicit KernelRmsNormCastDoubleBuf(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                GM_ADDR y_fp32,
                                const RmsNormCastTilingData* tiling)
    {
        num_row_ = tiling->num_row;
        num_col_ = tiling->num_col;
        num_col_aligned_ = tiling->num_col_aligned;
        rows_per_tile_ = tiling->rows_per_tile;
        inv_num_col_ = tiling->inv_num_col;
        epsilon_ = tiling->epsilon;
        is_aligned_ = ((num_col_ & 15u) == 0u);

        const uint32_t block_idx = GetBlockIdx();
        const uint32_t base_rows = tiling->base_rows_per_core;
        const uint32_t tail_rows = tiling->tail_rows;
        const uint32_t my_rows = base_rows + (block_idx < tail_rows ? 1u : 0u);
        row_begin_ = block_idx * base_rows + Min(block_idx, tail_rows);
        row_end_ = row_begin_ + my_rows;

        const uint64_t total_elems = static_cast<uint64_t>(num_row_) * num_col_;
        x_gm_.SetGlobalBuffer((__gm__ T*)x, total_elems);
        gamma_gm_.SetGlobalBuffer((__gm__ T*)gamma, num_col_);
        y_gm_.SetGlobalBuffer((__gm__ T*)y, total_elems);
        y_fp32_gm_.SetGlobalBuffer((__gm__ float*)y_fp32, total_elems);

        const uint32_t tile_col_elems = rows_per_tile_ * num_col_aligned_;
        pipe_->InitBuffer(in_queue_x_, 2, tile_col_elems * sizeof(T));
        pipe_->InitBuffer(out_queue_y_, 2, tile_col_elems * sizeof(T));
        pipe_->InitBuffer(out_queue_y_fp32_, 2, tile_col_elems * sizeof(float));

        if constexpr (IsSame<T, half>::value) {
            pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(half));
        } else {
            pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(float));
        }
        if constexpr (CHUNKED_WORK) {
            pipe_->InitBuffer(work_buf_, (2u * FOLD_CHUNK) * sizeof(float));
        } else {
            pipe_->InitBuffer(work_buf_, num_col_aligned_ * sizeof(float));
        }
        pipe_->InitBuffer(reduce_buf_, (REDUCE_SCRATCH_ELEMS + RSTD_SLOTS_ELEMS) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (row_begin_ >= row_end_) {
            return;
        }
        LocalTensor<float> reduce = reduce_buf_.Get<float>();

        if constexpr (IsSame<T, half>::value) {
            LocalTensor<half> gamma_local = gamma_buf_.Get<half>();
            DataCopyCustom<half>(gamma_local, gamma_gm_, num_col_);
            const TEventID gamma_ev = pipe_->AllocEventID<HardEvent::MTE2_V>();
            SetFlag<HardEvent::MTE2_V>(gamma_ev);
            CopyInTile(0);
            WaitFlag<HardEvent::MTE2_V>(gamma_ev);
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(gamma_ev);
            RunLoop<half>(gamma_local, reduce);
        } else {
            // Overlap cold gamma load with tile-0 X prefetch in PIPE_MTE2.
            LocalTensor<T> gamma_tmp = in_queue_x_.template AllocTensor<T>();
            DataCopyCustom<T>(gamma_tmp, gamma_gm_, num_col_);
            in_queue_x_.EnQue(gamma_tmp);
            CopyInTile(0);
            gamma_tmp = in_queue_x_.template DeQue<T>();
            LocalTensor<float> gamma_fp32 = gamma_buf_.Get<float>();
            Cast(gamma_fp32, gamma_tmp, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            in_queue_x_.FreeTensor(gamma_tmp);
            RunLoop<float>(gamma_fp32, reduce);
        }
    }

private:
    // UB tile memory-layout contract shared by CopyInTile / ComputeTile / CopyOutTile:
    // - is_aligned_ (num_col_ % 16 == 0): tightly packed [cur_rows, num_col_] layout with
    //   row stride vec_stride = num_col_ (loaded/stored via a single contiguous DataCopy).
    // - !is_aligned_ (num_col_ % 16 != 0): 32B-row-padded [cur_rows, num_col_aligned_] layout
    //   with row stride vec_stride = num_col_aligned_ (each row transferred via DataCopyCustom).
    __aicore__ inline void CopyInTile(uint32_t tile_idx)
    {
        const uint32_t r0 = row_begin_ + tile_idx * rows_per_tile_;
        const uint32_t cur_rows = Min(rows_per_tile_, row_end_ - r0);
        LocalTensor<T> x_local = in_queue_x_.template AllocTensor<T>();
        if (is_aligned_) {
            DataCopy(x_local, x_gm_[static_cast<uint64_t>(r0) * num_col_], cur_rows * num_col_);
        } else {
            for (uint32_t r = 0; r < cur_rows; ++r) {
                DataCopyCustom<T>(
                    x_local[r * num_col_aligned_],
                    x_gm_[static_cast<uint64_t>(r0 + r) * num_col_],
                    num_col_);
            }
        }
        in_queue_x_.EnQue(x_local);
    }

    template <typename GammaT>
    __aicore__ inline void RunLoop(LocalTensor<GammaT>& gamma_local,
                                   LocalTensor<float>& reduce)
    {
        LocalTensor<float> work = work_buf_.Get<float>();
        LocalTensor<float> rstd_buf = reduce[REDUCE_SCRATCH_ELEMS];
        Duplicate(rstd_buf, 0.0f, RSTD_SLOTS_ELEMS);
        PipeBarrier<PIPE_V>();
        const uint32_t total_my_rows = row_end_ - row_begin_;
        const uint32_t num_tiles = 1u + (total_my_rows - 1u) / rows_per_tile_;

        for (uint32_t t = 0; t < num_tiles; ++t) {
            if (t + 1u < num_tiles) {
                CopyInTile(t + 1u);
            }
            const uint32_t r0 = row_begin_ + t * rows_per_tile_;
            const uint32_t cur_rows = Min(rows_per_tile_, row_end_ - r0);
            ComputeTile(cur_rows, gamma_local, work, reduce, rstd_buf);
            CopyOutTile(r0, cur_rows);
        }
    }

    __aicore__ inline void ReduceRowSq(const LocalTensor<float>& dst,
                                       const LocalTensor<float>& row_f32,
                                       const LocalTensor<float>& work,
                                       const LocalTensor<float>& reduce)
    {
        if constexpr (!CHUNKED_WORK) {
            Mul(work, row_f32, row_f32, num_col_);
            PipeBarrier<PIPE_V>();
            if constexpr (!IsSame<T, half>::value) {
                // Scale BF16 squares before reduction so large finite inputs
                // (e.g., 2^60) cannot overflow FP32 during accumulation.
                Muls(work, work, inv_num_col_, num_col_);
                PipeBarrier<PIPE_V>();
            }
            ReduceSumFast<8192>(dst, work, reduce, static_cast<int32_t>(num_col_));
        } else {
            LocalTensor<float> tmp = work[FOLD_CHUNK];
            Mul(work, row_f32, row_f32, FOLD_CHUNK);
            PipeBarrier<PIPE_V>();
            if constexpr (!IsSame<T, half>::value) {
                Muls(work, work, inv_num_col_, FOLD_CHUNK);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t off = FOLD_CHUNK; off < num_col_; off += FOLD_CHUNK) {
                const uint32_t len = Min(num_col_ - off, FOLD_CHUNK);
                Mul(tmp, row_f32[off], row_f32[off], len);
                PipeBarrier<PIPE_V>();
                if constexpr (!IsSame<T, half>::value) {
                    Muls(tmp, tmp, inv_num_col_, len);
                    PipeBarrier<PIPE_V>();
                }
                Add(work, work, tmp, len);
                PipeBarrier<PIPE_V>();
            }
            ReduceSumFast<2048>(dst, work, reduce, static_cast<int32_t>(FOLD_CHUNK));
        }
    }

    template <typename GammaT>
    __aicore__ inline void ComputeTile(uint32_t cur_rows,
                                       LocalTensor<GammaT>& gamma_local,
                                       LocalTensor<float>& work,
                                       LocalTensor<float>& reduce,
                                       LocalTensor<float>& rstd_buf)
    {
        LocalTensor<T> x_local = in_queue_x_.template DeQue<T>();
        LocalTensor<T> y_local = out_queue_y_.template AllocTensor<T>();
        LocalTensor<float> y_fp32_local = out_queue_y_fp32_.template AllocTensor<float>();

        const uint32_t vec_stride = is_aligned_ ? num_col_ : num_col_aligned_;
        if (is_aligned_) {
            Cast(y_fp32_local, x_local, RoundMode::CAST_NONE, cur_rows * num_col_);
        } else {
            for (uint32_t r = 0; r < cur_rows; ++r) {
                Cast(y_fp32_local[r * vec_stride], x_local[r * vec_stride], RoundMode::CAST_NONE, num_col_);
            }
        }
        PipeBarrier<PIPE_V>();
        in_queue_x_.FreeTensor(x_local);

        for (uint32_t r = 0; r < cur_rows; ++r) {
            LocalTensor<float> row_f32 = y_fp32_local[r * vec_stride];
            ReduceRowSq(rstd_buf[r * 8u], row_f32, work, reduce);
        }

        const uint32_t rstd_elems = cur_rows * 8u;
        if constexpr (IsSame<T, half>::value) {
            // FP16_MAX^2 * H fits comfortably in FP32, so post-reduction scaling is overflow-safe.
            Muls(rstd_buf, rstd_buf, inv_num_col_, rstd_elems);
            PipeBarrier<PIPE_V>();
        }
        Adds(rstd_buf, rstd_buf, epsilon_, rstd_elems);
        PipeBarrier<PIPE_V>();
        Sqrt(rstd_buf, rstd_buf, rstd_elems);
        PipeBarrier<PIPE_V>();

        // TQue never allocates HardEvent::V_S, so EVENT_ID0 is disjoint.
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        for (uint32_t r = 0; r < cur_rows; ++r) {
            const float rstd = 1.0f / rstd_buf.GetValue(r * 8u);
            LocalTensor<float> row_f32 = y_fp32_local[r * vec_stride];
            LocalTensor<T> row_y = y_local[r * vec_stride];
            Muls(row_f32, row_f32, rstd, num_col_);
            PipeBarrier<PIPE_V>();
            if constexpr (IsSame<T, half>::value) {
                Cast(row_y, row_f32, RoundMode::CAST_NONE, num_col_);
                PipeBarrier<PIPE_V>();
                Mul(row_y, row_y, gamma_local, num_col_);
            } else {
                Mul(row_f32, row_f32, gamma_local, num_col_);
                PipeBarrier<PIPE_V>();
                Cast(row_y, row_f32, RoundMode::CAST_RINT, num_col_);
            }
            PipeBarrier<PIPE_V>();
        }

        // The FP32 output deliberately widens the rounded low-precision output
        // so downstream consumers (e.g., HashTopK) observe bit-exact `y.float()`
        // values consistent with the returned `y` tensor.
        if (is_aligned_) {
            Cast(y_fp32_local, y_local, RoundMode::CAST_NONE, cur_rows * num_col_);
        } else {
            for (uint32_t r = 0; r < cur_rows; ++r) {
                Cast(y_fp32_local[r * vec_stride], y_local[r * vec_stride], RoundMode::CAST_NONE, num_col_);
            }
        }
        PipeBarrier<PIPE_V>();

        out_queue_y_.EnQue(y_local);
        out_queue_y_fp32_.EnQue(y_fp32_local);
    }

    __aicore__ inline void CopyOutTile(uint32_t r0, uint32_t cur_rows)
    {
        LocalTensor<T> y_local = out_queue_y_.template DeQue<T>();
        LocalTensor<float> y_fp32_local = out_queue_y_fp32_.template DeQue<float>();
        if (is_aligned_) {
            const uint64_t off = static_cast<uint64_t>(r0) * num_col_;
            DataCopy(y_gm_[off], y_local, cur_rows * num_col_);
            DataCopy(y_fp32_gm_[off], y_fp32_local, cur_rows * num_col_);
        } else {
            for (uint32_t r = 0; r < cur_rows; ++r) {
                const uint64_t off = static_cast<uint64_t>(r0 + r) * num_col_;
                DataCopyCustom<T>(y_gm_[off], y_local[r * num_col_aligned_], num_col_);
                DataCopyCustom<float>(y_fp32_gm_[off], y_fp32_local[r * num_col_aligned_], num_col_);
            }
        }
        out_queue_y_.FreeTensor(y_local);
        out_queue_y_fp32_.FreeTensor(y_fp32_local);
    }

    TPipe* pipe_;
    TQue<QuePosition::VECIN, 2> in_queue_x_;
    TQue<QuePosition::VECOUT, 2> out_queue_y_;
    TQue<QuePosition::VECOUT, 2> out_queue_y_fp32_;
    TBuf<TPosition::VECCALC> gamma_buf_;
    TBuf<TPosition::VECCALC> work_buf_;
    TBuf<TPosition::VECCALC> reduce_buf_;
    GlobalTensor<T> x_gm_;
    GlobalTensor<T> gamma_gm_;
    GlobalTensor<T> y_gm_;
    GlobalTensor<float> y_fp32_gm_;
    uint32_t num_row_;
    uint32_t num_col_;
    uint32_t num_col_aligned_;
    uint32_t rows_per_tile_;
    uint32_t row_begin_;
    uint32_t row_end_;
    float inv_num_col_;
    float epsilon_;
    bool is_aligned_;
};

// Lightweight zero-TQue compact kernel (12 B/col + 1 KiB or 8 KiB reduce_buf):
//   (1) Small-batch decode (num_row <= core_num, 1 row/core) avoids TQue setup
//       overhead and overlaps row-0 X and gamma DMA in PIPE_MTE2.
//   (2) Very wide hidden sizes (up to max UB capacity) preserve full parity
//       with the original 12 B/col + 1024 B budget.
template <typename T>
class KernelRmsNormCastCompact {
public:
    __aicore__ inline explicit KernelRmsNormCastCompact(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                GM_ADDR y_fp32,
                                const RmsNormCastTilingData* tiling)
    {
        num_row_ = tiling->num_row;
        num_col_ = tiling->num_col;
        num_col_aligned_ = tiling->num_col_aligned;
        use_small_reduce_ = (tiling->rows_per_tile == 0u);
        inv_num_col_ = tiling->inv_num_col;
        epsilon_ = tiling->epsilon;

        const uint32_t block_idx = GetBlockIdx();
        const uint32_t base_rows = tiling->base_rows_per_core;
        const uint32_t tail_rows = tiling->tail_rows;
        const uint32_t my_rows = base_rows + (block_idx < tail_rows ? 1u : 0u);
        row_begin_ = block_idx * base_rows + Min(block_idx, tail_rows);
        row_end_ = row_begin_ + my_rows;

        const uint64_t total_elems = static_cast<uint64_t>(num_row_) * num_col_;
        x_gm_.SetGlobalBuffer((__gm__ T*)x, total_elems);
        gamma_gm_.SetGlobalBuffer((__gm__ T*)gamma, num_col_);
        y_gm_.SetGlobalBuffer((__gm__ T*)y, total_elems);
        y_fp32_gm_.SetGlobalBuffer((__gm__ float*)y_fp32, total_elems);

        pipe_->InitBuffer(x_buf_, num_col_aligned_ * sizeof(T));
        pipe_->InitBuffer(gamma_buf_, num_col_aligned_ * sizeof(T));
        pipe_->InitBuffer(fp32_buf_, num_col_aligned_ * sizeof(float));
        pipe_->InitBuffer(work_buf_, num_col_aligned_ * sizeof(float));
        pipe_->InitBuffer(reduce_buf_, (use_small_reduce_ ? 256u : 2048u) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (row_begin_ >= row_end_) {
            return;
        }
        LocalTensor<T> gamma_local = gamma_buf_.Get<T>();
        LocalTensor<T> x_local = x_buf_.Get<T>();
        LocalTensor<float> x_fp32 = fp32_buf_.Get<float>();
        LocalTensor<float> work = work_buf_.Get<float>();
        LocalTensor<float> reduce = reduce_buf_.Get<float>();

        // Issue row-0 X and gamma back-to-back in PIPE_MTE2 so gamma DMA hides
        // behind the row-0 square-and-reduce computation.
        const uint64_t first_off = static_cast<uint64_t>(row_begin_) * num_col_;
        DataCopyCustom<T>(x_local, x_gm_[first_off], num_col_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        DataCopyCustom<T>(gamma_local, gamma_gm_, num_col_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t row = row_begin_; row < row_end_; ++row) {
            const uint64_t offset = static_cast<uint64_t>(row) * num_col_;
            if (row > row_begin_) {
                DataCopyCustom<T>(x_local, x_gm_[offset], num_col_);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();
            Mul(work, x_fp32, x_fp32, num_col_);
            PipeBarrier<PIPE_V>();
            if constexpr (!IsSame<T, half>::value) {
                // Scale BF16 squares before reduction so large finite inputs
                // (e.g., 2^60) cannot overflow FP32 during accumulation.
                Muls(work, work, inv_num_col_, num_col_);
                PipeBarrier<PIPE_V>();
            }
            if (use_small_reduce_) {
                ReduceSumFast<2048>(work, work, reduce, static_cast<int32_t>(num_col_));
            } else {
                ReduceSumFast<16320>(work, work, reduce, static_cast<int32_t>(num_col_));
            }

            if constexpr (IsSame<T, half>::value) {
                // FP16_MAX^2 * H fits comfortably in FP32, so post-reduction scaling is overflow-safe.
                Muls(work, work, inv_num_col_, 1);
                PipeBarrier<PIPE_V>();
            }
            Adds(work, work, epsilon_, 1);
            PipeBarrier<PIPE_V>();
            Sqrt(work, work, 1);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            const float rstd = 1.0f / work.GetValue(0);

            if (row == row_begin_) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            Muls(x_fp32, x_fp32, rstd, num_col_);
            PipeBarrier<PIPE_V>();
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

            // The FP32 output deliberately widens the rounded low-precision output
            // so downstream consumers (e.g., HashTopK) observe bit-exact `y.float()`
            // values consistent with the returned `y` tensor.
            Cast(x_fp32, x_local, RoundMode::CAST_NONE, num_col_);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            DataCopyCustom<T>(y_gm_[offset], x_local, num_col_);
            DataCopyCustom<float>(y_fp32_gm_[offset], x_fp32, num_col_);
            if (row + 1u < row_end_) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
            }
        }
    }

private:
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
    uint32_t row_begin_;
    uint32_t row_end_;
    float inv_num_col_;
    float epsilon_;
    bool use_small_reduce_;
};
#endif
