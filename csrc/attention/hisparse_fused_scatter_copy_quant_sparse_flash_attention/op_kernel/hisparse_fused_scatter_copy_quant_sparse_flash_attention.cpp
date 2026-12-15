/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hisparse_fused_scatter_copy_quant_sparse_flash_attention.cpp
 * \brief
 */

#ifndef HISPARSE_QUANT_SFA_PREFETCH
#define HISPARSE_QUANT_SFA_PREFETCH 1
#endif

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hisparse_template_tiling_key.h"
#include "hisparse_copy.h"

#if (__CCE_AICORE__ == 310)
using HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla = HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData;
#include "arch35/hisparse_kernel_mla.h"
#elif (__CCE_AICORE__ == 220)
#include "arch22/hisparse_kernel_mla.h"
#endif

template<bool SPLIT_HEADS>
__global__ __aicore__ void hisparse_fused_scatter_copy_quant_sparse_flash_attention(
    GM_ADDR query, GM_ADDR hbmKvBytes, GM_ADDR dramKvBytes,
    GM_ADDR sourceBlockTable, GM_ADDR residentBlockTable, GM_ADDR hotBlockTable,
    GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKey, GM_ADDR isFirstFill,
    GM_ADDR topkSrcIds, GM_ADDR topkDstSlots, GM_ADDR topkMissCounts,
    GM_ADDR copySrcIds, GM_ADDR copyDstSlots, GM_ADDR copyCounts,
    GM_ADDR hbmKvAlias, GM_ADDR attentionOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)hbmKvAlias;
    GET_TILING_DATA_WITH_STRUCT(HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData, capacityTiling, tiling);
    auto tilingData = capacityTiling;
    AscendC::TPipe pipe;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    const auto route = hisparse_detail::GetCopyRoute(
        copyCounts, isFirstFill, topkMissCounts, actualSeqLengthsQuery, actualSeqLengthsKey, tilingData);
    if (route.activeRequests == 0) return;
    // Keep the launch geometry and workspace from capacity tiling. Restrict both
    // the copy pass and the attention schedulers to the current replay's prefix.
    tilingData.baseParams.batchSize = route.activeRequests;
    tilingData.baseParams.qSeqSize = route.activeQueries;
    if (route.copyAll || route.hasFirstFill) {
        hisparse_detail::UnionCopy(pipe, hbmKvBytes, dramKvBytes, hotBlockTable,
            sourceBlockTable, copySrcIds, copyDstSlots, copyCounts, isFirstFill, route.copyAll, tilingData);
#if (__CCE_AICORE__ == 220)
        // Release the union-copy UB before allocating the arch22 vector-service buffers.
        pipe.Reset();
#endif
    }
    using QueryType = typename std::conditional<ORIG_DTYPE_QUERY == DT_BF16, bfloat16_t, half>::type;
#if (__CCE_AICORE__ == 310)
    using Cube = typename std::conditional<g_coreType == AscendC::AIC,
        BaseApi::QSFAMatmulService<QueryType, fp8_e4m3fn_t, float, QueryType, false, true,
            QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>,
        BaseApi::QSFAMatmulServiceDummy<QueryType, fp8_e4m3fn_t, float, QueryType, false, true,
            QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>>::type;
    using Vector = typename std::conditional<g_coreType == AscendC::AIC,
        BaseApi::QSFAVectorServiceDummy<QueryType, fp8_e4m3fn_t, float, QueryType, false, true,
            QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>,
        BaseApi::QSFAVectorService<QueryType, fp8_e4m3fn_t, float, QueryType, false, true,
            QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, QSFATemplateMode::SCFA_TEMPLATE_MODE, SPLIT_HEADS>>::type;
    BaseApi::HisparseFusedScatterCopyQuantSparseFlashAttentionMla<Cube, Vector> op;
    op.Init(query, hbmKvBytes, topkDstSlots, topkSrcIds, hotBlockTable,
        actualSeqLengthsQuery, actualSeqLengthsKey, attentionOut, userWorkspace, &tilingData, &pipe);
    op.InitSourceAwareGather(dramKvBytes, sourceBlockTable, residentBlockTable, topkMissCounts,
        isFirstFill, &tilingData, !route.copyAll,
        userWorkspace + hisparse_detail::AttentionWorkspaceBytes(
            tilingData.singleCoreParams.usedCoreNum));
    op.Process();
#elif (__CCE_AICORE__ == 220)
    using namespace hisparse_detail;
    const auto params = MakeArch22Tiling(tilingData);
    using Base = QSFAType<QueryType, int8_t, QueryType, false, QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, V_TEMPLATE>;
    KvQuantSparseFlashAttentionVllmMla<QSFAArch22Type<Base, Arch22Tiling, Arch22Gather>> op;
    if ASCEND_IS_AIV {
        op.Gather().Init(tilingData, hbmKvBytes, dramKvBytes, sourceBlockTable, residentBlockTable, hotBlockTable,
            actualSeqLengthsQuery, isFirstFill, topkDstSlots, topkMissCounts, route.copyAll);
    }
    op.Init(query, hbmKvBytes, hbmKvBytes, topkSrcIds, nullptr, nullptr, hotBlockTable,
        actualSeqLengthsQuery, actualSeqLengthsKey, attentionOut, nullptr, nullptr, userWorkspace, &params,
        tiling, &pipe);
    op.Process();
#endif
}
