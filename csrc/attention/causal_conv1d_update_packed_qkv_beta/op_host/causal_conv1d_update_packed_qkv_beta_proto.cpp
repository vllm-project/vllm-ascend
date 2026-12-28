// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "../op_kernel/packed_conv1d_tiling_data.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* received = context->GetInputShape(0);
    const auto* state = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    auto* beta = context->GetOutputShape(1);
    auto* stateOut = context->GetOutputShape(2);
    if (received == nullptr || received->GetDimNum() != 3 || state == nullptr || output == nullptr ||
        beta == nullptr || stateOut == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto capacity = received->GetDim(1);
    *output = {capacity, kda_packed_conv::kChannels};
    *beta = {1, capacity, kda_packed_conv::kHeads};
    *stateOut = *state;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_BF16);
    context->SetOutputDataType(2, context->GetInputDataType(1));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CausalConv1dUpdatePackedQkvBeta)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
}  // namespace ops
