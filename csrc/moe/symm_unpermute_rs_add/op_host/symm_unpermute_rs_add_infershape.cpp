/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <register/op_impl_registry.h>
#include "runtime/infer_shape_context.h"

namespace ops {

ge::graphStatus InferShape4SymmUnpermuteRsAdd(gert::InferShapeContext* context)
{
    const auto* permutedShape = context->GetInputShape(0);
    auto* outputShape = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    if (permutedShape == nullptr || outputShape == nullptr || attrs == nullptr ||
        permutedShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* mLocPtr = attrs->GetInt(4);
    if (mLocPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t mLoc = *mLocPtr;
    const int64_t hidden = permutedShape->GetDim(1);
    *outputShape = gert::Shape({mLoc > 0 ? mLoc : 1, hidden});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4SymmUnpermuteRsAdd(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SymmUnpermuteRsAdd)
    .InferShape(InferShape4SymmUnpermuteRsAdd)
    .InferDataType(InferDataType4SymmUnpermuteRsAdd);

} // namespace ops
