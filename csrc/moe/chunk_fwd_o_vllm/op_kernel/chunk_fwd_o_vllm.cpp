/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file chunk_fwd_o_vllm.cpp
 * \brief
 */

// #include "chunk_fwd_o_vllm.h"
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
#include "kernel_utils/arch20/compat_310p.h"
#include "arch20/gemm/kernel/gdn_fwd_o_kernel.hpp"
#else
#include "arch22/gemm/kernel/gdn_fwd_o_kernel.hpp"
#endif
#include "lib/matmul_intf.h"

using namespace Catlass;

extern "C" __global__ __aicore__ void chunk_fwd_o_vllm(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR h,
                                                         GM_ADDR g, GM_ADDR cu_seqlens, GM_ADDR chunk_offsets,
                                                         GM_ADDR o, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    // A6 (Ascend960DT/PR) uses a 1:1 Cube:Vector ratio. The A5 1:2 mix makes
    // the AIC wait for an AIV partition that was never launched (507014).
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#elif defined(CATLASS_UNIFIED_CORE)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif

    GM_ADDR user = AscendC::GetUserWorkspace(workspace);

    __gm__ ChunkFwdOVllmTilingData *__restrict gdnFwdOTilingData = reinterpret_cast<__gm__ ChunkFwdOVllmTilingData *__restrict>(tiling);
    using workspaceType = float;
    // dtype: 0 - fp16, 1 - bf16, 2 - fp32
#ifndef CATLASS_UNIFIED_CORE
    if (gdnFwdOTilingData->dataType == 1) {
        if (gdnFwdOTilingData->gDataType == 2) {
            using GDNFwdOKernel = Catlass::Gemm::Kernel::GDNFwdOKernel<bfloat16_t, float, workspaceType>;
            GDNFwdOKernel gdnFwdO;
            gdnFwdO.Init(q, k, v, h, g, cu_seqlens, chunk_offsets, o, tiling, user);
            gdnFwdO.Process();
        } else {
            using GDNFwdOKernel = Catlass::Gemm::Kernel::GDNFwdOKernel<bfloat16_t, bfloat16_t, workspaceType>;
            GDNFwdOKernel gdnFwdO;
            gdnFwdO.Init(q, k, v, h, g, cu_seqlens, chunk_offsets, o, tiling, user);
            gdnFwdO.Process();
        }
    } else
#endif
    {
        if (gdnFwdOTilingData->gDataType == 2) {
            using GDNFwdOKernel = Catlass::Gemm::Kernel::GDNFwdOKernel<half, float, workspaceType>;
            GDNFwdOKernel gdnFwdO;
            gdnFwdO.Init(q, k, v, h, g, cu_seqlens, chunk_offsets, o, tiling, user);
            gdnFwdO.Process();
        } else {
            using GDNFwdOKernel = Catlass::Gemm::Kernel::GDNFwdOKernel<half, half, workspaceType>;
            GDNFwdOKernel gdnFwdO;
            gdnFwdO.Init(q, k, v, h, g, cu_seqlens, chunk_offsets, o, tiling, user);
            gdnFwdO.Process();
        }
    }
}
