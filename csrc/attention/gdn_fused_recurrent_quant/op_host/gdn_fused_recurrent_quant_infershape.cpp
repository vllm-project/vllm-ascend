/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_fused_recurrent_quant_infershape.cpp
 * \brief out = value shape (bf16); state/state_scale outputs mirror their
 *        in-place inputs (int8 / fp32).
 */
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"

using namespace gert;
namespace ops {

namespace {
constexpr size_t VALUE_INDEX = 2;
constexpr size_t STATE_INDEX = 4;
constexpr size_t STATE_SCALE_INDEX = 5;
constexpr size_t VALUE_DIM = 3;
constexpr size_t STATE_DIM = 4;
constexpr size_t SCALE_DIM = 4;
} // namespace

static ge::graphStatus InferShapeGdnFusedRecurrentQuant(InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto shapeValue = context->GetInputShape(VALUE_INDEX);
    auto shapeState = context->GetInputShape(STATE_INDEX);
    auto shapeScale = context->GetInputShape(STATE_SCALE_INDEX);
    if (shapeValue == nullptr || shapeState == nullptr || shapeScale == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto shapeOut = context->GetOutputShape(0);
    auto shapeStateOut = context->GetOutputShape(1);
    auto shapeScaleOut = context->GetOutputShape(2);
    if (shapeOut == nullptr || shapeStateOut == nullptr || shapeScaleOut == nullptr) {
        return ge::GRAPH_FAILED;
    }

    shapeOut->SetDimNum(VALUE_DIM);
    for (size_t i = 0; i < VALUE_DIM; i++) {
        shapeOut->SetDim(i, shapeValue->GetDim(i));
    }
    shapeStateOut->SetDimNum(STATE_DIM);
    for (size_t i = 0; i < STATE_DIM; i++) {
        shapeStateOut->SetDim(i, shapeState->GetDim(i));
    }
    shapeScaleOut->SetDimNum(SCALE_DIM);
    for (size_t i = 0; i < SCALE_DIM; i++) {
        shapeScaleOut->SetDim(i, shapeScale->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeGdnFusedRecurrentQuant(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_INT8);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GdnFusedRecurrentQuant)
    .InferShape(InferShapeGdnFusedRecurrentQuant)
    .InferDataType(InferDataTypeGdnFusedRecurrentQuant);
} // namespace ops
