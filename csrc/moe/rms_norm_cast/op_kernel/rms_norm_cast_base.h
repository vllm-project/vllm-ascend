/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_BASE_H
#define VLLM_ASCEND_RMS_NORM_CAST_BASE_H

#include "kernel_operator.h"

namespace RmsNormCast {
using namespace AscendC;

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220 && __CCE_AICORE__ != 310
#define bfloat16_t int16_t
#endif

constexpr int32_t NUM_PER_REP_FP32 = 64;
constexpr int32_t NUM_PER_BLK_FP32 = 8;

template <typename T>
__aicore__ inline T Min(T left, T right)
{
    return left < right ? left : right;
}

template <typename Tp, Tp value_>
struct IntegralConstant {
    static constexpr Tp value = value_;
};
using TrueType = IntegralConstant<bool, true>;
using FalseType = IntegralConstant<bool, false>;
template <typename, typename>
struct IsSame : public FalseType {};
template <typename Tp>
struct IsSame<Tp, Tp> : public TrueType {};

// Hazard-free multi-stage vector sum reduction via BlockReduceSum, avoiding
// dstRepStride=0 RAW stalls on every repeat. `MAX_FOLD_ELEMS` equals
// (reduce_scratch_floats / 8) * 64:
//   - 8192  (1024 floats = 4 KiB) for DoubleBuf up to H = 8192
//   - 16320 (2040/2048 floats = 8 KiB, <= 255 repeats) for Compact up to H = 15616 on 192 KiB UB
//   - 2048  (256  floats = 1 KiB) for Compact extreme H up to 16288
// `src` may be modified in-place; the scalar sum lands in `dst[0]`.
template <int32_t MAX_FOLD_ELEMS>
__aicore__ inline void ReduceSumFast(
    const LocalTensor<float>& dst, const LocalTensor<float>& src,
    const LocalTensor<float>& reduce, int32_t count)
{
    static_assert(MAX_FOLD_ELEMS <= 255 * NUM_PER_REP_FP32 &&
                      (MAX_FOLD_ELEMS % NUM_PER_REP_FP32) == 0,
                  "MAX_FOLD_ELEMS must fit 8-bit repeat count (<= 255) and be 64-aligned");
    if (count > MAX_FOLD_ELEMS) {
        for (int32_t off = MAX_FOLD_ELEMS; off < count; off += MAX_FOLD_ELEMS) {
            const int32_t len = Min(count - off, MAX_FOLD_ELEMS);
            Add(src, src, src[off], len);
            PipeBarrier<PIPE_V>();
        }
        count = MAX_FOLD_ELEMS;
    }

    if (count <= NUM_PER_REP_FP32) {
        WholeReduceSum<float>(dst, src, count, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        return;
    }

    const int32_t repeat_times = count / NUM_PER_REP_FP32;
    const int32_t tail_count = count % NUM_PER_REP_FP32;
    if (tail_count > 0) {
        Add(src, src, src[repeat_times * NUM_PER_REP_FP32], tail_count, 1, {1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
    }

    BlockReduceSum<float>(reduce, src, repeat_times, NUM_PER_REP_FP32, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    int32_t reduced_elems = repeat_times * NUM_PER_BLK_FP32;

    if (reduced_elems > NUM_PER_REP_FP32) {
        // Dedicated multi-stage large-H reduction path (count >= 576; widths 513..575 fold
        // their tail into the first 512 elements): `src` is reused as intermediate scratch
        // and overwritten in-place by the second BlockReduceSum below.
        const int32_t r2 = reduced_elems / NUM_PER_REP_FP32;
        const int32_t t2 = reduced_elems % NUM_PER_REP_FP32;
        if (t2 > 0) {
            Add(reduce, reduce, reduce[r2 * NUM_PER_REP_FP32], t2, 1, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
        }
        BlockReduceSum<float>(src, reduce, r2, NUM_PER_REP_FP32, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        reduced_elems = r2 * NUM_PER_BLK_FP32;

        if constexpr (MAX_FOLD_ELEMS > 4096) {
            if (reduced_elems > NUM_PER_REP_FP32) {
                const int32_t r3 = reduced_elems / NUM_PER_REP_FP32;
                const int32_t t3 = reduced_elems % NUM_PER_REP_FP32;
                if (t3 > 0) {
                    Add(src, src, src[r3 * NUM_PER_REP_FP32], t3, 1, {1, 1, 1, 8, 8, 8});
                    PipeBarrier<PIPE_V>();
                }
                WholeReduceSum<float>(reduce, src, NUM_PER_REP_FP32, r3, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(dst, reduce, r3, 1, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        WholeReduceSum<float>(dst, src, reduced_elems, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    } else {
        WholeReduceSum<float>(dst, reduce, reduced_elems, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, typename U, typename R>
__aicore__ inline void DataCopyCustom(
    const U& dst, const R& src, uint32_t count)
{
    constexpr uint32_t values_per_block = ONE_BLK_SIZE / sizeof(T);
    if ((count & (values_per_block - 1u)) == 0u) {
        DataCopy(dst, src, count);
        return;
    }
#if (defined(__CCE_AICORE__) && __CCE_AICORE__ == 220) || \
    (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
    DataCopyParams params;
    params.blockLen = count * sizeof(T);
    params.blockCount = 1;
    if constexpr (IsSame<U, LocalTensor<T>>::value) {
        DataCopyPadParams pad_params;
        DataCopyPad(dst, src, params, pad_params);
    } else {
        DataCopyPad(dst, src, params);
    }
#else
    if constexpr (IsSame<U, LocalTensor<T>>::value) {
        DataCopy(dst, src, AlignUp(count, values_per_block));
    } else {
        if (count < values_per_block) {
            DataCopy(dst, src, values_per_block);
        } else {
            const int32_t aligned_count = count / values_per_block * values_per_block;
            DataCopy(dst, src, aligned_count);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
            for (int32_t i = 0; i < static_cast<int32_t>(values_per_block); ++i) {
                const T value = src.GetValue(count - values_per_block + i);
                src.SetValue(i, value);
            }
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
            DataCopy(dst[count - values_per_block], src, values_per_block);
        }
    }
#endif
}
}  // namespace RmsNormCast
#endif
