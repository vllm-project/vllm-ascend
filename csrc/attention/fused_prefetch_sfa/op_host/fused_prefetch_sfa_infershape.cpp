/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"

namespace ops {
namespace {
ge::graphStatus Infer(gert::InferShapeContext* context)
{
    if (!context || !context->GetComputeNodeInfo()) return ge::GRAPH_FAILED;
    const auto n = context->GetComputeNodeInfo()->GetInputsNum();
    if (n < 4) return ge::GRAPH_FAILED;
    const auto* query = context->GetInputShape(0);
    const auto* hot = context->GetInputShape(n - 4);
    auto* attention = context->GetOutputShape(0);
    auto* max = context->GetOutputShape(1);
    auto* sum = context->GetOutputShape(2);
    auto* nextHot = context->GetOutputShape(3);
    if (!query || !hot || !attention || !max || !sum || !nextHot || query->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    *attention = *query;
    attention->SetDim(2, 512);
    max->SetDimNum(1);
    max->SetDim(0, 0);
    *sum = *max;
    *nextHot = *hot;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype(gert::InferDataTypeContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    context->SetOutputDataType(3, ge::DT_UINT8);
    return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(FusedPrefetchSFA).InferShape(Infer).InferDataType(InferDtype);
}  // namespace ops
