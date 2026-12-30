// SPDX-License-Identifier: Apache-2.0
#include "mega_post_sfa_gate_shape.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShapeMegaPostSfaGate(gert::InferShapeContext* context) {
    MegaPostGateDimensions p{};
    auto* out = context->GetOutputShape(0);
    if (out == nullptr || !ReadMegaPostGateDimensions(context->GetAttrs(), p)) {
        return ge::GRAPH_FAILED;
    }
    *out = gert::Shape({p.tpSize * p.oCap * p.chunkSize});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMegaPostSfaGate(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MegaPostSfaGate).InferShape(InferShapeMegaPostSfaGate).InferDataType(InferDataTypeMegaPostSfaGate);
}  // namespace ops
