// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "graph/types.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const auto* query = context->GetInputShape(0);
    auto* out = context->GetOutputShape(0);
    if (query == nullptr || query->GetDimNum() != 3 || out == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *out = *query;
    out->SetDim(2, 512);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedSparseAttentionOverlapC8).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
