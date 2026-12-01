// SPDX-License-Identifier: Apache-2.0
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    if (xShape == nullptr || xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const int64_t* channelsPtr = attrs != nullptr ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    const bool* useCombinePtr = attrs != nullptr ? attrs->GetAttrPointer<bool>(3) : nullptr;
    const bool* fuseCombinePtr = attrs != nullptr ? attrs->GetAttrPointer<bool>(4) : nullptr;
    const int64_t channels = (channelsPtr != nullptr && *channelsPtr > 0) ? *channelsPtr : 4;
    const bool useCombine = useCombinePtr != nullptr ? *useCombinePtr : true;
    const bool fuseCombine = fuseCombinePtr != nullptr ? *fuseCombinePtr : false;

    const int64_t m = xShape->GetDim(0);
    const int64_t d = xShape->GetDim(1);
    const int64_t h = d / channels;

    auto* mixedShape = context->GetOutputShape(0);
    auto* injectShape = context->GetOutputShape(1);
    auto* combinedShape = context->GetOutputShape(2);
    if (mixedShape == nullptr || injectShape == nullptr || combinedShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    mixedShape->SetDimNum(2);
    mixedShape->SetDim(0, m);
    mixedShape->SetDim(1, h);

    if (useCombine) {
        injectShape->SetDimNum(2);
        injectShape->SetDim(0, m);
        injectShape->SetDim(1, channels);
    } else {
        injectShape->SetDimNum(1);
        injectShape->SetDim(0, 16);
    }

    if (fuseCombine) {
        *combinedShape = *xShape;
    } else {
        combinedShape->SetDimNum(1);
        combinedShape->SetDim(0, 16);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto dt = context->GetInputDataType(0);
    context->SetOutputDataType(0, dt);
    context->SetOutputDataType(1, dt);
    context->SetOutputDataType(2, dt);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HcGatedResidualNz).InferShape(InferShape).InferDataType(InferDataType);

} // namespace ops
