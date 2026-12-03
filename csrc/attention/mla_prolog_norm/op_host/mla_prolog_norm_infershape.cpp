#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeMlaPrologNorm(gert::InferShapeContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || context->GetRequiredInputShape(8) == nullptr || context->GetRequiredInputShape(9) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto input = context->GetRequiredInputShape(0);
    const auto gamma = context->GetRequiredInputShape(1);
    if (input == nullptr || input->GetDimNum() < 2 || gamma == nullptr || gamma->GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    int64_t rows = 1;
    for (size_t axis = 0; axis + 1 < input->GetDimNum(); ++axis) {
        const int64_t dim = input->GetDim(axis);
        if (dim < 0) {
            rows = -1;
            break;
        }
        rows *= dim;
    }
    const int64_t width = gamma->GetDim(0);
    const bool quant = *attrs->GetInt(0) == 2;
    auto normalized = *input;
    normalized.SetDim(normalized.GetDimNum() - 1, width);
    *context->GetOutputShape(0) = quant ? gert::Shape({0}) : normalized;
    *context->GetOutputShape(1) = quant ? gert::Shape({rows, width}) : gert::Shape({0});
    *context->GetOutputShape(2) = quant ? gert::Shape({rows}) : gert::Shape({0});
    *context->GetOutputShape(3) = *context->GetRequiredInputShape(8);
    *context->GetOutputShape(4) = *context->GetRequiredInputShape(9);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMlaPrologNorm(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_INT8);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    context->SetOutputDataType(3, context->GetRequiredInputDataType(8));
    context->SetOutputDataType(4, context->GetRequiredInputDataType(9));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaPrologNorm)
    .InferShape(InferShapeMlaPrologNorm)
    .InferDataType(InferDataTypeMlaPrologNorm);
} // namespace ops
