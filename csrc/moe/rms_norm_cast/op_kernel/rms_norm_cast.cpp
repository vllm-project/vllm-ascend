/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#include "rms_norm_cast.h"
#include "rms_norm_cast_tiled.h"
#include "rms_norm_cast_fast.h"

using namespace AscendC;

#define RUN_RMS_NORM_CAST(TYPE)                     \
    do {                                            \
        KernelRmsNormCast<TYPE> op(&pipe);          \
        op.Init(x, gamma, y, y_fp32, &tiling_data); \
        op.Process();                               \
    } while (0)

extern "C" __global__ __aicore__ void rms_norm_cast(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR y_fp32,
    GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);
    if (TILING_KEY_IS(1)) {
        RUN_RMS_NORM_CAST(half);
    } else if (TILING_KEY_IS(3)) {
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
        RUN_RMS_NORM_CAST(bfloat16_t);
#endif
    } else if (TILING_KEY_IS(2)) {
        RUN_RMS_NORM_CAST(float);
    } else if (TILING_KEY_IS(4)) {
        KernelRmsNormCastTiled<float> op(&pipe);
        op.Init(x, gamma, y, y_fp32, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(6)) {
        // compute_fp32 on a float16 input whose row exceeds the whole-row UB
        // budget: the tiled kernel widens every tile, computes in FP32 and
        // rounds only y.
        KernelRmsNormCastTiled<half> op(&pipe);
        op.Init(x, gamma, y, y_fp32, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(7)) {
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
        KernelRmsNormCastTiled<bfloat16_t> op(&pipe);
        op.Init(x, gamma, y, y_fp32, &tiling_data);
        op.Process();
#endif
    } else if (TILING_KEY_IS(5)) {
        RmsNormCast::KernelRmsNormCastFast<float> op(&pipe);
        op.Init(x, gamma, y, y_fp32, &tiling_data);
        op.Process();
    }
}
