// SPDX-License-Identifier: Apache-2.0
#include "fast_concat_qkv_beta_shape.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeFastConcatQkvBeta(gert::InferShapeContext* context) {
    const auto* qkv = context->GetInputShape(0);
    const auto* beta = context->GetInputShape(1);
    auto* out = context->GetOutputShape(0);
    if (qkv == nullptr || beta == nullptr || out == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto betaWidth = GetFastConcatBetaWidth(*qkv, *beta);
    if (betaWidth == 0) {
        return ge::GRAPH_FAILED;
    }
    *out = gert::Shape({qkv->GetDim(0), qkv->GetDim(1) + betaWidth});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFastConcatQkvBeta(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FastConcatQkvBeta).InferShape(InferShapeFastConcatQkvBeta).InferDataType(InferDataTypeFastConcatQkvBeta);
}  // namespace ops
