// Licensed under CANN Open Software License Agreement Version 2.0.
#include "register/op_impl_registry.h"

namespace ops {
namespace {
ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *cache = context->GetInputShape(0);
    auto *output = context->GetOutputShape(0);
    if (cache == nullptr || output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *output = *cache;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(KvFp4352QuantScatterVllm).InferShape(InferShape).InferDataType(InferDtype);
} // namespace ops
