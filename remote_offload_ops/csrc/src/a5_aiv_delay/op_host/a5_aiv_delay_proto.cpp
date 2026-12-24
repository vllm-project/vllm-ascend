// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include <register/op_impl_registry.h>

namespace ops {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferDtype(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(A5AivDelay).InferShape(InferShape).InferDataType(InferDtype);
}  // namespace ops
