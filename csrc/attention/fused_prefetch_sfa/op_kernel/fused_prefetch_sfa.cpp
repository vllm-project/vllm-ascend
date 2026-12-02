/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "fused_prefetch_sfa_template_tiling_key.h"
#if !defined(__DAV_C310_CUBE__)
#include "compact_prefetch.h"
#endif
// Support the flattened AscendC installation and the source-tree layout.
#if __has_include("../kv_quant_sparse_flash_attention_vllm/arch35/kv_quant_sparse_flash_attention_vllm_kernel_mla.h")
#include "../kv_quant_sparse_flash_attention_vllm/arch35/kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#elif __has_include("../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_kernel_mla.h")
#include "../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#else
#include "../../kv_quant_sparse_flash_attention_vllm/op_kernel/arch35/kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#endif

using namespace AscendC;

// One mixed AIC:2*AIV launch. The packed C8 specialization has
// RoPE, BF16 query/output, FP8-packed KV and non-paged TND/TND layouts.
template<int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T,
         int TEMPLATE_MODE, int IS_SPLIT_G>
__global__ __aicore__ void fused_prefetch_sfa(GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR sparseIndices, GM_ADDR keyScale, GM_ADDR valueScale, GM_ADDR blocktable,
    GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKV, GM_ADDR nextHot,
    GM_ADDR srcPlan, GM_ADDR dstPlan, GM_ADDR counts, GM_ADDR attentionOut,
    GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR prefetchHotOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(FLASH_DECODE == 0 && PAGE_ATTENTION == 0 && IS_SPLIT_G == 0 &&
                  LAYOUT_T == QSFA_LAYOUT_TND && KV_LAYOUT_T == QSFA_LAYOUT_TND &&
                  TEMPLATE_MODE == V_TEMPLATE, "unsupported FusedPrefetchSFA tiling key");
    constexpr auto layout = QSFA_LAYOUT::TND;
    constexpr auto mode = static_cast<QSFATemplateMode>(TEMPLATE_MODE);
#if defined(__DAV_C310_CUBE__)
    using Cube = BaseApi::QSFAMatmulService<bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t,
        false, false, layout, layout, mode, false, false, false>;
    using Vec = BaseApi::QSFAVectorServiceDummy<bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t,
        false, false, layout, layout, mode, false, false, false>;
    const FusedPrefetchSFATilingDataMla *meta = nullptr;
#else
    using Cube = BaseApi::QSFAMatmulServiceDummy<bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t,
        false, false, layout, layout, mode, false, false, false>;
    using Vec = BaseApi::QSFAVectorService<bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t,
        false, false, layout, layout, mode, false, false, false>;
    GET_TILING_DATA_WITH_STRUCT(FusedPrefetchSFATilingDataMla, tilingData, tiling);
    const FusedPrefetchSFATilingDataMla *meta = &tilingData;
#endif
    TPipe pipe;
    BaseApi::KvQuantSparseFlashAttentionVllmMla<Cube, Vec, true> op;
    op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
        actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum,
        GetUserWorkspace(workspace), meta, &pipe);
    if (op.Process()) {
#if !defined(__DAV_C310_CUBE__)
        const auto &params = meta->baseParams;
        const uint32_t worker = GetBlockIdx() - fused_prefetch::kAivsPerPair * meta->singleCoreParams.usedCoreNum;
        constexpr uint32_t workers = fused_prefetch::kCopyPairs * fused_prefetch::kAivsPerPair;
        hisparse_compact::RunPrefetch(pipe, reinterpret_cast<GM_ADDR>(params.prefetchHostAddress),
            prefetchHotOut, srcPlan, dstPlan, counts, params.qSeqSize, params.sparseBlockCount,
            params.prefetchHostRows, params.prefetchHotRows, params.prefetchBlockRows,
            params.prefetchStrideBytes, worker, workers);
#endif
    }
}
