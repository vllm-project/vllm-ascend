/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#include "lib/matmul_intf.h"
#endif

#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc++11-narrowing"
#endif
#include "a2_fullb_kernel.hpp"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace {

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
template <class Element, bool TwoWaves, bool Direct128>
__aicore__ inline void RunHcA2FullBNz(GM_ADDR x, GM_ADDR wDownNz, GM_ADDR wUpNz, GM_ADDR gamma, GM_ADDR prevOut,
                                      GM_ADDR prevInject, GM_ADDR mixed, GM_ADDR inject, GM_ADDR combinedOut,
                                      GM_ADDR userWs, GM_ADDR tiling, const HcForwardMulSumTilingData& tilingData)
{
    using Kernel = Catlass::Gemm::Kernel::SmallModelA2::HcForwardSmallFullBKernel<
        Element, 1, Catlass::Arch::AtlasA2, HcForwardMulSumTilingData, TwoWaves, Direct128>;
    typename Kernel::Params params{};
    params.ptrX = x;
    params.ptrWDownNz = wDownNz;
    params.ptrWUpNz = wUpNz;
    params.ptrGamma = gamma;
    params.ptrPrevOut = prevOut;
    params.ptrPrevInject = prevInject;
    params.ptrMixed = mixed;
    params.ptrInject = inject;
    params.ptrCombinedOut = combinedOut;
    params.userWs = userWs;
    params.tiling = tiling;
    params.tilingFromUnpacked = 1;
    params.tilingUnpacked = &tilingData;
    Kernel{}(params);
}
#endif

} // namespace

extern "C" __global__ __aicore__ void hc_gated_residual_nz(GM_ADDR x, GM_ADDR w_down_nz, GM_ADDR w_up_nz, GM_ADDR gamma,
                                                           GM_ADDR prev_out, GM_ADDR prev_inject, GM_ADDR mixed,
                                                           GM_ADDR inject, GM_ADDR combined_out, GM_ADDR workspace,
                                                           GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HcGatedResidualNzTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(6, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(7, KERNEL_TYPE_MIX_AIC_1_2);

    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
    using Element = bfloat16_t;
    if (TILING_KEY_IS(4)) {
        const bool eligible = (tilingData.M >= 1u && tilingData.M <= 64u) && tilingData.D == 10240u &&
                              tilingData.R == 320u && tilingData.C == 4u && tilingData.H == 2560u &&
                              tilingData.usedAic >= 16u && tilingData.splitkFactor == 10u;
        if (!eligible) {
            return;
        }
        RunHcA2FullBNz<Element, false, false>(x, w_down_nz, w_up_nz, gamma, prev_out, prev_inject, mixed, inject,
                                              combined_out, userWs, tiling, tilingData);
    } else if (TILING_KEY_IS(6)) {
        const bool eligible = tilingData.M > 64u && tilingData.M <= 128u && tilingData.D == 10240u &&
                              tilingData.R == 320u && tilingData.C == 4u && tilingData.H == 2560u &&
                              tilingData.usedAic >= 16u && tilingData.splitkFactor == 10u;
        if (!eligible) {
            return;
        }
        RunHcA2FullBNz<Element, true, false>(x, w_down_nz, w_up_nz, gamma, prev_out, prev_inject, mixed, inject,
                                             combined_out, userWs, tiling, tilingData);
    } else if (TILING_KEY_IS(7)) {
        const bool eligible = tilingData.M > 128u && tilingData.M <= 512u && tilingData.D == 10240u &&
                              tilingData.R == 320u && tilingData.C == 4u && tilingData.H == 2560u &&
                              tilingData.usedAic >= 16u && tilingData.splitkFactor == 10u;
        if (!eligible) {
            return;
        }
        RunHcA2FullBNz<Element, true, true>(x, w_down_nz, w_up_nz, gamma, prev_out, prev_inject, mixed, inject,
                                            combined_out, userWs, tiling, tilingData);
    }
#endif
}
