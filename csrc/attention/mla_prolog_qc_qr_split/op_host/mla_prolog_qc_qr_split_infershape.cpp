#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

using namespace gert;

namespace ops {
static ge::graphStatus InferShapeMlaPrologQcQrSplit(InferShapeContext *context)
{
    const auto input = context->GetInputShape(0);
    auto qc = context->GetOutputShape(0);
    auto qr = context->GetOutputShape(1);
    auto attrs = context->GetAttrs();
    if (input == nullptr || qc == nullptr || qr == nullptr || attrs == nullptr || input->GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    const auto numHeads = attrs->GetAttrPointer<int64_t>(0);
    const auto dimHead = attrs->GetAttrPointer<int64_t>(1);
    const auto dimRope = attrs->GetAttrPointer<int64_t>(2);
    if (numHeads == nullptr || dimHead == nullptr || dimRope == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t rank = input->GetDimNum();
    qc->SetDimNum(3);
    qr->SetDimNum(rank + 1);
    int64_t totalTokens = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        totalTokens *= input->GetDim(i);
        qr->SetDim(i, input->GetDim(i));
    }
    qc->SetDim(0, *numHeads);
    qc->SetDim(1, totalTokens);
    qc->SetDim(2, *dimHead);
    qr->SetDim(rank - 1, *numHeads);
    qr->SetDim(rank, *dimRope);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMlaPrologQcQrSplit(InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaPrologQcQrSplit)
    .InferShape(InferShapeMlaPrologQcQrSplit)
    .InferDataType(InferDataTypeMlaPrologQcQrSplit);
}
