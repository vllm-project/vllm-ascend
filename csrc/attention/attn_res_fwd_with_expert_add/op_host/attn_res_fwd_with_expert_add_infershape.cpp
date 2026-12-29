// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *prefix = context->GetInputShape(0);
    if (prefix == nullptr) return ge::GRAPH_FAILED;
    for (int i = 0; i < 2; ++i) {
        *context->GetOutputShape(i) = *prefix;
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    const auto dtype = context->GetInputDataType(0);
    for (int i = 0; i < 2; ++i) {
        context->SetOutputDataType(i, dtype);
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(AttnResFwdWithExpertAdd).InferShape(InferShape).InferDataType(InferDataType);
}
