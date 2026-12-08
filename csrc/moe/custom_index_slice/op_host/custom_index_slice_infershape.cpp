#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* c) {
    auto* attrs = c->GetAttrs();
    if (!attrs || !c->GetOutputShape(0) || !attrs->GetInt(0) || !attrs->GetInt(1)) return ge::GRAPH_FAILED;
    const int64_t rows = *attrs->GetInt(0), cols = *attrs->GetInt(1);
    if (rows < 0 || cols < 0) return ge::GRAPH_FAILED;
    auto* out = c->GetOutputShape(0);
    out->SetDimNum(2); out->SetDim(0, rows); out->SetDim(1, cols);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDtype(gert::InferDataTypeContext* c) {
    if (c->GetInputDataType(0) != ge::DT_INT64 && c->GetInputDataType(0) != ge::DT_INT32) return ge::GRAPH_FAILED;
    c->SetOutputDataType(0, c->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CustomIndexSlice).InferShape(InferShape).InferDataType(InferDtype);
}
