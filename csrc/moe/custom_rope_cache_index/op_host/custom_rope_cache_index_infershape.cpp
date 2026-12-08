#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* c) {
    const auto* x=c->GetInputShape(0); const auto* pos=c->GetInputShape(1); auto* out=c->GetOutputShape(0);
    if (!x || !pos || !out || x->GetDimNum()!=2 || pos->GetDimNum()!=2) return ge::GRAPH_FAILED;
    out->SetDimNum(3); out->SetDim(0,pos->GetDim(0)); out->SetDim(1,pos->GetDim(1)); out->SetDim(2,x->GetDim(1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDtype(gert::InferDataTypeContext* c) {
    const auto dtype=c->GetInputDataType(0);
    if ((dtype!=ge::DT_BF16 && dtype!=ge::DT_FLOAT16 && dtype!=ge::DT_FLOAT) || c->GetInputDataType(1)!=ge::DT_INT64) return ge::GRAPH_FAILED;
    c->SetOutputDataType(0,dtype); return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CustomRopeCacheIndex).InferShape(InferShape).InferDataType(InferDtype);
}
