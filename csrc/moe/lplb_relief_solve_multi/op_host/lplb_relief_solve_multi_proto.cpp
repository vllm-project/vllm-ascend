/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lplb_relief_solve_multi_proto.cpp
 * \brief
 */

#include <register/op_impl_registry.h>

using namespace ge;

namespace {

static ge::graphStatus InferShapeLplbReliefSolveMulti(gert::InferShapeContext *context)
{
    auto attrs = context->GetAttrs();
    const int64_t *nWeights = attrs->GetAttrPointer<int64_t>(4);
    gert::Shape *weightsShape = context->GetOutputShape(0);
    weightsShape->SetDimNum(1);
    weightsShape->SetDim(0, *nWeights);
    gert::Shape *availShape = context->GetOutputShape(1);
    availShape->SetDimNum(1);
    availShape->SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLplbReliefSolveMulti(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(LplbReliefSolveMulti)
    .InferShape(InferShapeLplbReliefSolveMulti)
    .InferDataType(InferDataTypeLplbReliefSolveMulti);
