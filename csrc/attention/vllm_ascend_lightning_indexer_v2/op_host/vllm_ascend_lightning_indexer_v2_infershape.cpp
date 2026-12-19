// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferLightningIndexerDcp(gert::InferShapeContext *ctx)
{
    const auto *q = ctx->GetInputShape(0);
    const auto *attrs = ctx->GetAttrs();
    const auto *topk = attrs ? attrs->GetInt(0) : nullptr;
    auto *indices = ctx->GetOutputShape(0);
    auto *scores = ctx->GetOutputShape(1);
    if (!q || q->GetDimNum() != 3 || !topk || !indices || !scores) {
        return ge::GRAPH_FAILED;
    }
    *scores = *indices = gert::Shape({q->GetDim(0), 1, *topk});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferLightningIndexerDcpType(gert::InferDataTypeContext *ctx)
{
    ctx->SetOutputDataType(0, ge::DT_INT32);
    ctx->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(VllmAscendLightningIndexerV2)
    .InferShape(InferLightningIndexerDcp).InferDataType(InferLightningIndexerDcpType);
} // namespace ops
