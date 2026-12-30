/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <register/op_impl_registry.h>

namespace ops {

static ge::graphStatus InferShapeSparseFlashMlaInt8Kv(gert::InferShapeContext *context)
{
    const auto &query = *context->GetInputShape(0);
    *context->GetOutputShape(0) = query;
    auto *lse = context->GetOutputShape(1);
    const auto *attrs = context->GetAttrs();
    if (lse != nullptr) {
        *lse = *attrs->GetAttrPointer<bool>(9) ? gert::Shape{1, query.GetDim(0), query.GetDim(1)} : gert::Shape{0};
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSparseFlashMlaInt8Kv(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SparseFlashMlaInt8Kv)
    .InferShape(InferShapeSparseFlashMlaInt8Kv)
    .InferDataType(InferDataTypeSparseFlashMlaInt8Kv);
} // namespace ops
