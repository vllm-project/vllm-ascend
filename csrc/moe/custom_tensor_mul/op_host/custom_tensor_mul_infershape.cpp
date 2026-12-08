#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* c) {
    if (!c->GetInputShape(0) || !c->GetOutputShape(0)) return ge::GRAPH_FAILED;
    *c->GetOutputShape(0) = *c->GetInputShape(0);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDtype(gert::InferDataTypeContext* c) {
    const auto dtype = c->GetInputDataType(0);
    if (dtype != c->GetInputDataType(1) ||
        (dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT)) return ge::GRAPH_FAILED;
    c->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CustomTensorMul).InferShape(InferShape).InferDataType(InferDtype);
}
