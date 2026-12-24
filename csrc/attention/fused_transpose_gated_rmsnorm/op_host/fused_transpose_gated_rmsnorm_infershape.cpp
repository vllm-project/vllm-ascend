// SPDX-License-Identifier: Apache-2.0
#include "fused_transpose_gated_rmsnorm_shape.h"

namespace {
ge::graphStatus inferShape(gert::InferShapeContext* context) {
    auto* output = context->GetOutputShape(0);
    optiling::KdaNormDimensions p{};
    if (output == nullptr || !optiling::readKdaNormDimensions(context->GetAttrs(), p)) {
        return ge::GRAPH_FAILED;
    }
    *output = gert::Shape({p.tpSize, p.capacity, p.rankHeads, 128});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus inferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(FusedTransposeGatedRmsnorm).InferShape(inferShape).InferDataType(inferDataType);
