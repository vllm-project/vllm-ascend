/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HISPARSE_QUANT_SFA_ARCH22_KERNEL_MLA_H
#define HISPARSE_QUANT_SFA_ARCH22_KERNEL_MLA_H

#include "hisparse_gather.h"

// The arch22 service uses these mode values from the standalone QSFA template key.
constexpr int C_TEMPLATE = 0;
constexpr int V_TEMPLATE = 1;
#include "kv_quant_sparse_flash_attention_vllm_kernel_mla.h"

namespace hisparse_detail {
// Local view of the fixed TND / token-sparse / no-flash-decode specialization.
struct Arch22Tiling {
    struct Base : decltype(HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData::baseParams) {
        uint32_t actualLenDimsQ, actualLenDimsKV;
        static constexpr uint32_t sparseBlockSize = 1;
        static constexpr bool returnSoftmaxLse = false;
        static constexpr uint32_t kvWorkspacePages = 0, kvWorkspaceMinReads = 0;
    } baseParams;
    decltype(HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData::singleCoreParams) singleCoreParams;
    struct { uint32_t mBaseSize, s2BaseSize; } innerSplitParams;
    struct { uint32_t mmResUbSize, bmm2ResUbSize; } singleCoreTensorSize;
    struct { uint32_t s2; } splitKVParams;
};

__aicore__ inline Arch22Tiling MakeArch22Tiling(const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData &td)
{
    const uint32_t heads = td.baseParams.nNumOfQInOneGroup;
    const uint32_t rows = Arch22MatmulRows(heads);
    return {{td.baseParams, td.baseParams.batchSize, td.baseParams.batchSize}, td.singleCoreParams,
        {heads, ARCH22_S2_TILE}, {rows * ARCH22_S2_TILE, rows * QUERY_DIM}, {0}};
}
} // namespace hisparse_detail
#endif
