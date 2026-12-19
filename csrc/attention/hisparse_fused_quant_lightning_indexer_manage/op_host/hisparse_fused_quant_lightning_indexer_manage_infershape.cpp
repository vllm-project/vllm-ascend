/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifdef VLLM_HISPARSE_LIM_ARCH35

#include <cstddef>
#include <cstdint>
#include "../op_kernel/arch35/lim_request_limits.h"

#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t QUERY = 2;
constexpr size_t BLOCK_TABLE = 5;
constexpr size_t CACHE_POOL = 13;
constexpr int64_t TOPK = lim_request_limits::TOPK;
constexpr int64_t MISS_CAPACITY = lim_request_limits::MISS_CAPACITY;
}

static ge::graphStatus InferShapeHisparseFusedQuantLightningIndexerManage(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(QUERY) == nullptr ||
        context->GetInputShape(BLOCK_TABLE) == nullptr ||
        context->GetInputShape(CACHE_POOL) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t totalQueries = context->GetInputShape(QUERY)->GetDim(0);
    const int64_t batch = context->GetInputShape(BLOCK_TABLE)->GetDim(0);
    for (size_t i = 0; i < 7; ++i) {
        if (context->GetOutputShape(i) == nullptr) return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = gert::Shape({totalQueries, 1, TOPK});
    *context->GetOutputShape(1) = gert::Shape({totalQueries, 1, TOPK});
    *context->GetOutputShape(2) = gert::Shape({totalQueries});
    *context->GetOutputShape(3) = gert::Shape({batch, MISS_CAPACITY});
    *context->GetOutputShape(4) = gert::Shape({batch, MISS_CAPACITY});
    *context->GetOutputShape(5) = gert::Shape({batch});
    *context->GetOutputShape(6) = *context->GetInputShape(CACHE_POOL);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeHisparseFusedQuantLightningIndexerManage(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 7; ++i) context->SetOutputDataType(i, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

#else

#include "../op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_constants.h"
#include <register/op_impl_registry.h>
#include "error/ops_error.h"

namespace ops {
constexpr uint32_t QUERY_INDEX = 2;
constexpr uint32_t BLOCK_TABLE_INDEX = 5;
constexpr uint32_t CACHE_POOL_INDEX = 13;
constexpr int64_t TOPK = HisparseLIMQuantConfig::TOPK;
constexpr int64_t MISS_CAPACITY = HisparseLIMQuantConfig::MISS_CAPACITY;

static ge::graphStatus InferShapeHisparseFusedQuantLightningIndexerManage(gert::InferShapeContext *context)
{
    OPS_ERR_IF(context == nullptr,
               OPS_LOG_E("HisparseFusedQuantLightningIndexerManage",
                         "InferShapeContext is nullptr."),
               return ge::GRAPH_FAILED);
    const gert::Shape *query = context->GetInputShape(QUERY_INDEX);
    const gert::Shape *blockTable = context->GetInputShape(BLOCK_TABLE_INDEX);
    const gert::Shape *cache = context->GetInputShape(CACHE_POOL_INDEX);
    OPS_LOG_E_IF_NULL(context, query, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, blockTable, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, cache, return ge::GRAPH_FAILED);
    OPS_ERR_IF(query->GetDimNum() != 3 || blockTable->GetDimNum() != 2 || cache->GetDimNum() != 2,
               OPS_LOG_E(context, "invalid fused_li_manage_mtp input ranks."),
               return ge::GRAPH_FAILED);
    const int64_t t = query->GetDim(0);
    const int64_t b = blockTable->GetDim(0);
    gert::Shape *topkSrc = context->GetOutputShape(0);
    gert::Shape *topkDst = context->GetOutputShape(1);
    gert::Shape *topkMiss = context->GetOutputShape(2);
    gert::Shape *missSrc = context->GetOutputShape(3);
    gert::Shape *missDst = context->GetOutputShape(4);
    gert::Shape *missCount = context->GetOutputShape(5);
    gert::Shape *cacheOut = context->GetOutputShape(6);
    OPS_LOG_E_IF_NULL(context, topkSrc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, topkDst, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, topkMiss, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, missSrc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, missDst, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, missCount, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, cacheOut, return ge::GRAPH_FAILED);
    topkSrc->SetDimNum(3);
    topkSrc->SetDim(0, t);
    topkSrc->SetDim(1, 1);
    topkSrc->SetDim(2, TOPK);
    *topkDst = *topkSrc;
    topkMiss->SetDimNum(1);
    topkMiss->SetDim(0, t);
    missSrc->SetDimNum(2);
    missSrc->SetDim(0, b);
    missSrc->SetDim(1, MISS_CAPACITY);
    *missDst = *missSrc;
    missCount->SetDimNum(1);
    missCount->SetDim(0, b);
    *cacheOut = *cache;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeHisparseFusedQuantLightningIndexerManage(gert::InferDataTypeContext *context)
{
    OPS_ERR_IF(context == nullptr,
               OPS_LOG_E("HisparseFusedQuantLightningIndexerManage",
                         "InferDataTypeContext is nullptr."),
               return ge::GRAPH_FAILED);
    for (uint32_t i = 0; i < 7; ++i) context->SetOutputDataType(i, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

#endif

IMPL_OP_INFERSHAPE(HisparseFusedQuantLightningIndexerManage)
    .InferShape(InferShapeHisparseFusedQuantLightningIndexerManage)
    .InferDataType(InferDataTypeHisparseFusedQuantLightningIndexerManage);
} // namespace ops
