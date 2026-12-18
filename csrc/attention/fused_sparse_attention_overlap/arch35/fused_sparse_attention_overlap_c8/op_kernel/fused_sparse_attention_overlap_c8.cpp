// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "kernel_operator.h"
#include "c8_tiling_data.h"
#include "c8_kernel_mla.h"

using namespace AscendC;

// One TND query and one packed KV layout, without PA, split-G or flash decode.
using C8Kv = std::conditional_t<ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN, fp8_e4m3fn_t, int8_t>;

extern "C" __global__ __aicore__ void fused_sparse_attention_overlap_c8(
    GM_ADDR query, GM_ADDR key, GM_ADDR sparseIndices, GM_ADDR hisparseHostCache, GM_ADDR hisparsePlan,
    GM_ADDR actualSeqLengthsQuery, GM_ADDR actualSeqLengthsKV, GM_ADDR attentionOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FusedSparseAttentionOverlapC8TilingData);
    TPipe pipe;
    using Cube = std::conditional_t<g_coreType == AscendC::AIC,
        BaseApi::QSFAMatmulService<bfloat16_t, C8Kv, float, bfloat16_t>,
        BaseApi::QSFAMatmulServiceDummy<bfloat16_t, C8Kv, float, bfloat16_t>>;
    using Vector = std::conditional_t<g_coreType == AscendC::AIC,
        BaseApi::QSFAVectorServiceDummy<bfloat16_t, C8Kv, float, bfloat16_t>,
        BaseApi::QSFAVectorService<bfloat16_t, C8Kv, float, bfloat16_t>>;
#if defined(__DAV_C310_CUBE__)
    const FusedSparseAttentionOverlapC8TilingData *meta = nullptr;
#else
    GET_TILING_DATA_WITH_STRUCT(FusedSparseAttentionOverlapC8TilingData, data, tiling);
    const auto *meta = &data;
#endif
    BaseApi::FusedSparseAttentionOverlapC8Mla<Cube, Vector> op;
    op.Init(query, key, key, sparseIndices, nullptr, nullptr, nullptr, actualSeqLengthsQuery, actualSeqLengthsKV,
            hisparseHostCache, hisparsePlan, attentionOut, nullptr, nullptr, GetUserWorkspace(workspace), meta, &pipe);
    op.Process();
}
