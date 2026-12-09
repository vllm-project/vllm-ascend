// SPDX-License-Identifier: Apache-2.0
#include "../schedule_shape.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* lengths = context->GetInputShape(0);
    auto* schedule = context->GetOutputShape(0);
    if (!lengths || !schedule || lengths->GetDimNum() != 1) return ge::GRAPH_FAILED;
    const auto requests = lengths->GetDim(0);
    *schedule = gert::Shape({2, requests < 0 ? -1 : qmla_meta::scheduleCols(requests)});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QmlaFastMeta).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
