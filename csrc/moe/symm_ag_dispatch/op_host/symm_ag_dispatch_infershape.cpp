/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <register/op_impl_registry.h>
#include "runtime/infer_shape_context.h"

namespace ops {

ge::graphStatus InferShape4SymmAgDispatch(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* idsShape = context->GetInputShape(2);
    const auto* attrs = context->GetAttrs();
    if (xShape == nullptr || idsShape == nullptr || attrs == nullptr ||
        xShape->GetDimNum() != 2 || idsShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* numRanksPtr = attrs->GetInt(2);
    const auto* mPadPtr = attrs->GetInt(3);
    const auto* numExpertsPtr = attrs->GetInt(5);
    if (numRanksPtr == nullptr || mPadPtr == nullptr || numExpertsPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t hidden = xShape->GetDim(1);
    const int64_t topK = idsShape->GetDim(1);
    const int64_t mGlob = (*numRanksPtr) * (*mPadPtr);
    const int64_t totalPairs = mGlob * topK;

    *context->GetOutputShape(0) = gert::Shape({totalPairs, hidden});
    *context->GetOutputShape(1) = gert::Shape({totalPairs, hidden / 32});
    *context->GetOutputShape(2) = gert::Shape({totalPairs});
    *context->GetOutputShape(3) = gert::Shape({*numExpertsPtr});
    *context->GetOutputShape(4) = gert::Shape({mGlob, topK});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4SymmAgDispatch(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT8_E4M3FN);
    context->SetOutputDataType(1, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(2, ge::DT_INT32);
    context->SetOutputDataType(3, ge::DT_INT64);
    context->SetOutputDataType(4, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SymmAgDispatch)
    .InferShape(InferShape4SymmAgDispatch)
    .InferDataType(InferDataType4SymmAgDispatch);

}  // namespace ops
