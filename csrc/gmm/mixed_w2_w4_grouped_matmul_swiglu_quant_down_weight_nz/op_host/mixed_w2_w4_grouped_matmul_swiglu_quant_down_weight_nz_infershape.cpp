/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t X_INDEX = 0;
constexpr size_t GATE_UP_NORM_SCALE_INDEX = 3;
constexpr size_t DOWN_NORM_SCALE_INDEX = 6;
constexpr size_t OUTPUT_INDEX = 0;
constexpr size_t INTERMEDIATE_SCALE_INDEX = 1;

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    const gert::Shape* downScaleShape = context->GetInputShape(DOWN_NORM_SCALE_INDEX);
    const gert::Shape* gateScaleShape = context->GetInputShape(GATE_UP_NORM_SCALE_INDEX);
    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_INDEX);
    gert::Shape* intermediateScaleShape = context->GetOutputShape(INTERMEDIATE_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, downScaleShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gateScaleShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, intermediateScaleShape);
    OP_CHECK_IF(xShape->GetDimNum() != 2 || downScaleShape->GetDimNum() != 2 || gateScaleShape->GetDimNum() != 2,
                OP_LOGE(context->GetNodeName(), "x and down_norm_scale must be two-dimensional"),
                return ge::GRAPH_FAILED);
    outputShape->SetDimNum(2);
    outputShape->SetDim(0, xShape->GetDim(0));
    outputShape->SetDim(1, downScaleShape->GetDim(1));
    intermediateScaleShape->SetDimNum(2);
    intermediateScaleShape->SetDim(0, xShape->GetDim(0));
    intermediateScaleShape->SetDim(1, gateScaleShape->GetDim(1) / 64);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    context->SetOutputDataType(OUTPUT_INDEX, ge::DT_BF16);
    context->SetOutputDataType(INTERMEDIATE_SCALE_INDEX, ge::DT_UINT8);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz)
    .InferShape(InferShape)
    .InferDataType(InferDataType);
} // namespace ops
