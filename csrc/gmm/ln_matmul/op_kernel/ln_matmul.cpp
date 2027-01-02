// SPDX-License-Identifier: Apache-2.0
/*!
 * \file ln_matmul.cpp
 * \brief LNMatmul kernel 入口: 融合 LayerNorm(AIV) + MatMul(AIC), 混合核 1:2。
 *
 * NOTE: KERNEL_TASK_TYPE_DEFAULT / REGISTER_TILING_DEFAULT 必须留在 __NPU_ARCH__ 宏之外,
 * 否则提取 tiling 结构体的特性预编译通道看不到它们。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ln_matmul_tiling_def.h"
#include "ln_matmul_impl.h"

using namespace AscendC;

// DTYPE_X 由编译框架按 x 的数据类型注入(fp16->half, bf16->bfloat16_t, fp32->float),
// 各 dtype 编译为独立 kernel 二进制, 无需运行时按 TilingKey 分发。
#ifndef DTYPE_X
#define DTYPE_X half
#endif

extern "C" __global__ __aicore__ void ln_matmul(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR gamma,
                                               GM_ADDR beta, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWs = GetUserWorkspace(workspace);  // 用户 workspace: 存 [M,K] xType LN 中间结果
    if (userWs == nullptr) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(optiling::LNMatmulTilingData, tilingDataIn, tiling);
    const optiling::LNMatmulTilingData* __restrict__ tilingData = &tilingDataIn;
    // 数据类型由编译期 DTYPE_X 决定; cube 累加固定 fp32。
    // transpose_weight 经 TilingKey 选择编译期模板分支(0=非转置, 1=转置)。
    if (TILING_KEY_IS(0)) {
        NsLNMatmul::LNMatmulImpl<DTYPE_X, float, false> op;
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.mm, &tilingData->mmTiling);
        op.Init(x, weight, bias, gamma, beta, y, userWs, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        NsLNMatmul::LNMatmulImpl<DTYPE_X, float, true> op;
        REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.mm, &tilingData->mmTiling);
        op.Init(x, weight, bias, gamma, beta, y, userWs, tilingData);
        op.Process();
    }
}
