/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/infer_shape_context.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace gert;

namespace ops {
namespace {
constexpr size_t VALUE_INDEX = 2;
constexpr size_t STATE_INDEX = 4;
constexpr size_t D_WINDOW_INDEX = 5;
constexpr size_t K_WINDOW_INDEX = 6;
constexpr size_t DECAY_WINDOW_INDEX = 7;

constexpr size_t OUT_INDEX = 0;
constexpr size_t STATE_OUT_INDEX = 1;
constexpr size_t D_WINDOW_OUT_INDEX = 2;
constexpr size_t K_WINDOW_OUT_INDEX = 3;
constexpr size_t DECAY_WINDOW_OUT_INDEX = 4;
} // namespace

static ge::graphStatus InferShapeFusedCurrentGatedDeltaRuleReplayssm(InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *valueShape = context->GetInputShape(VALUE_INDEX);
    const auto *stateShape = context->GetInputShape(STATE_INDEX);
    const auto *dShape = context->GetInputShape(D_WINDOW_INDEX);
    const auto *kShape = context->GetInputShape(K_WINDOW_INDEX);
    const auto *decShape = context->GetInputShape(DECAY_WINDOW_INDEX);
    auto *outShape = context->GetOutputShape(OUT_INDEX);
    auto *stateOutShape = context->GetOutputShape(STATE_OUT_INDEX);
    auto *dOutShape = context->GetOutputShape(D_WINDOW_OUT_INDEX);
    auto *kOutShape = context->GetOutputShape(K_WINDOW_OUT_INDEX);
    auto *decOutShape = context->GetOutputShape(DECAY_WINDOW_OUT_INDEX);

    if (valueShape == nullptr || stateShape == nullptr || dShape == nullptr || kShape == nullptr ||
        decShape == nullptr || outShape == nullptr || stateOutShape == nullptr || dOutShape == nullptr ||
        kOutShape == nullptr || decOutShape == nullptr) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "InferShape got null shape pointer.");
        return ge::GRAPH_FAILED;
    }

    *outShape = *valueShape;
    *stateOutShape = *stateShape;
    *dOutShape = *dShape;
    *kOutShape = *kShape;
    *decOutShape = *decShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFusedCurrentGatedDeltaRuleReplayssm(InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto outDtype = context->GetInputDataType(VALUE_INDEX);
    const auto stateDtype = context->GetInputDataType(STATE_INDEX);
    const auto dWinDtype = context->GetInputDataType(D_WINDOW_INDEX);
    const auto kWinDtype = context->GetInputDataType(K_WINDOW_INDEX);
    const auto decWinDtype = context->GetInputDataType(DECAY_WINDOW_INDEX);
    if (outDtype == ge::DT_UNDEFINED || stateDtype == ge::DT_UNDEFINED || dWinDtype == ge::DT_UNDEFINED ||
        kWinDtype == ge::DT_UNDEFINED || decWinDtype == ge::DT_UNDEFINED) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "InferDataType got DT_UNDEFINED input dtype.");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUT_INDEX, outDtype);
    context->SetOutputDataType(STATE_OUT_INDEX, stateDtype);
    context->SetOutputDataType(D_WINDOW_OUT_INDEX, dWinDtype);
    context->SetOutputDataType(K_WINDOW_OUT_INDEX, kWinDtype);
    context->SetOutputDataType(DECAY_WINDOW_OUT_INDEX, decWinDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedCurrentGatedDeltaRuleReplayssm)
    .InferShape(InferShapeFusedCurrentGatedDeltaRuleReplayssm)
    .InferDataType(InferDataTypeFusedCurrentGatedDeltaRuleReplayssm);

} // namespace ops
