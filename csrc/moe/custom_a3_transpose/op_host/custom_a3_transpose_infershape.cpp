#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* c) {
    auto* x=c->GetInputShape(0); auto* out=c->GetOutputShape(0);
    if(!x || !out) return ge::GRAPH_FAILED; if(x->GetDimNum()!=2) return ge::GRAPH_FAILED; out->SetDimNum(2); out->SetDim(0,x->GetDim(1)); out->SetDim(1,x->GetDim(0)); return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDtype(gert::InferDataTypeContext* c) { c->SetOutputDataType(0,c->GetInputDataType(0));return ge::GRAPH_SUCCESS; }
IMPL_OP_INFERSHAPE(CustomA3Transpose).InferShape(InferShape).InferDataType(InferDtype);
}
