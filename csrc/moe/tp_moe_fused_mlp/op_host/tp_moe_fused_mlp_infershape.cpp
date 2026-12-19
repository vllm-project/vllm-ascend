/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <register/op_impl_registry.h>
#include "runtime/infer_shape_context.h"

namespace ops {

ge::graphStatus InferShape4TpMoeFusedMlp(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    auto* outShape = context->GetOutputShape(0);
    if (xShape == nullptr || outShape == nullptr || xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    *outShape = gert::Shape({xShape->GetDim(0), xShape->GetDim(1)});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4TpMoeFusedMlp(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(TpMoeFusedMlp)
    .InferShape(InferShape4TpMoeFusedMlp)
    .InferDataType(InferDataType4TpMoeFusedMlp);

}  // namespace ops
