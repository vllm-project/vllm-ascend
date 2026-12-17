// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu_infershape.cpp
 * \brief Shape inference: y = [M, N/2] from x=[M,K], weight=[N,K].
 */

#include "register/op_impl_registry.h"
#include "runtime/infer_shape_context.h"

namespace ops {
namespace {
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_WEIGHT_INDEX = 1;
constexpr size_t OUTPUT_Y_INDEX = 0;
}  // namespace

ge::graphStatus InferShape4MatmulSwiglu(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(INPUT_X_INDEX);
    const auto* weightShape = context->GetInputShape(INPUT_WEIGHT_INDEX);
    auto* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    if (xShape == nullptr || weightShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 2 || weightShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t m = xShape->GetDim(0);
    const int64_t k = xShape->GetDim(1);
    const int64_t n = weightShape->GetDim(0);
    const int64_t kw = weightShape->GetDim(1);
    if (k <= 0 || n <= 0 || kw != k || (n % 2) != 0) {
        return ge::GRAPH_FAILED;
    }
    *yShape = gert::Shape({m, n / 2});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4MatmulSwiglu(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_Y_INDEX, context->GetInputDataType(INPUT_X_INDEX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MatmulSwiglu).InferShape(InferShape4MatmulSwiglu).InferDataType(InferDataType4MatmulSwiglu);

}  // namespace ops
