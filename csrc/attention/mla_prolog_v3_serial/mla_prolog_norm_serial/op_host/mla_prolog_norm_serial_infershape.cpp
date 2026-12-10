#include "register/op_impl_registry.h"
#include "../op_kernel/mla_prolog_norm_serial_const.h"

namespace ops {
using namespace mla_prolog_norm_serial_const;

static ge::graphStatus InferShapeMlaPrologNormSerial(gert::InferShapeContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || context->GetRequiredInputShape(INPUT_KV_CACHE) == nullptr ||
        context->GetRequiredInputShape(INPUT_KR_CACHE) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto input = context->GetRequiredInputShape(INPUT_X);
    const auto gamma = context->GetRequiredInputShape(INPUT_GAMMA_Q);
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
    const bool quant = *attrs->GetInt(ATTR_WEIGHT_QUANT_MODE) == WEIGHT_QUANT_INT8;
    auto normalized = *input;
    normalized.SetDim(normalized.GetDimNum() - 1, width);
    *context->GetOutputShape(OUTPUT_NORMALIZED) = quant ? gert::Shape({0}) : normalized;
    *context->GetOutputShape(OUTPUT_QUANTIZED) = quant ? gert::Shape({rows, width}) : gert::Shape({0});
    *context->GetOutputShape(OUTPUT_QUANT_SCALE) = quant ? gert::Shape({rows}) : gert::Shape({0});
    *context->GetOutputShape(OUTPUT_KV_CACHE) = *context->GetRequiredInputShape(INPUT_KV_CACHE);
    *context->GetOutputShape(OUTPUT_KR_CACHE) = *context->GetRequiredInputShape(INPUT_KR_CACHE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMlaPrologNormSerial(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_NORMALIZED, ge::DT_BF16);
    context->SetOutputDataType(OUTPUT_QUANTIZED, ge::DT_INT8);
    context->SetOutputDataType(OUTPUT_QUANT_SCALE, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_KV_CACHE, context->GetRequiredInputDataType(INPUT_KV_CACHE));
    context->SetOutputDataType(OUTPUT_KR_CACHE, context->GetRequiredInputDataType(INPUT_KR_CACHE));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaPrologNormSerial)
    .InferShape(InferShapeMlaPrologNormSerial)
    .InferDataType(InferDataTypeMlaPrologNormSerial);
} // namespace ops
