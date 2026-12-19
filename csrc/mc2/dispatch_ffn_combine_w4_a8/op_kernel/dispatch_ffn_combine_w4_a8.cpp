/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file dispatch_ffn_combine_w4a8.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "dispatch_ffn_combine_w4_a8_tiling.h"
#include "dispatch_ffn_combine_w4_a8.h"

using namespace AscendC;
using namespace DispatchFFNCombineW4A8Impl;
extern "C" __global__ __aicore__ void dispatch_ffn_combine_w4_a8(GM_ADDR x, GM_ADDR w1, GM_ADDR w2,  GM_ADDR expertId, GM_ADDR scale1, GM_ADDR scale2, GM_ADDR bias1, GM_ADDR bias2, GM_ADDR probs,
    GM_ADDR xActiveMask, GM_ADDR c, GM_ADDR expertTokenNums, GM_ADDR workspaceGM,  GM_ADDR tilingGM)
{
    REGISTER_TILING_DEFAULT(DispatchFFNCombineW4A8TilingData);
    if (TILING_KEY_IS(1000010)) {
        KERNEL_TASK_TYPE(1000010, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(DispatchFFNCombineW4A8TilingData, tilingData, tilingGM);
        DispatchFFNCombineW4A8<DTYPE_A, DTYPE_W1, DTYPE_OUT, false, true, false> op;
        op.Init(x, w1, w2, expertId, scale1, scale2, bias1, bias2, probs, xActiveMask, c, expertTokenNums, workspaceGM, tilingGM);
        op.Process();
    } else if (TILING_KEY_IS(1000011)) {
        KERNEL_TASK_TYPE(1000011, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(DispatchFFNCombineW4A8TilingData, tilingData, tilingGM);
        DispatchFFNCombineW4A8<DTYPE_A, DTYPE_W1, DTYPE_OUT, true, true, false> op;
        op.Init(x, w1, w2, expertId, scale1, scale2, bias1, bias2, probs, xActiveMask, c, expertTokenNums, workspaceGM, tilingGM);
        op.Process();
    } else if (TILING_KEY_IS(1000012)) {
        KERNEL_TASK_TYPE(1000012, KERNEL_TYPE_MIX_AIC_1_2);
        GET_TILING_DATA_WITH_STRUCT(DispatchFFNCombineW4A8TilingData, tilingData, tilingGM);
        DispatchFFNCombineW4A8<DTYPE_A, DTYPE_W1, DTYPE_OUT, true, true, true> op;
        op.Init(x, w1, w2, expertId, scale1, scale2, bias1, bias2, probs, xActiveMask, c, expertTokenNums, workspaceGM, tilingGM);
        op.Process();
    }
}
