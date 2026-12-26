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
 * \file lplb_route_map_multi_hist_proto.cpp
 * \brief
 */

#include <register/op_impl_registry.h>

using namespace ge;

namespace {

static ge::graphStatus InferShapeLplbRouteMapMultiHist(gert::InferShapeContext *context)
{
    const gert::Shape *idsShape = context->GetInputShape(0);
    gert::Shape *outShape = context->GetOutputShape(0);
    *outShape = *idsShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLplbRouteMapMultiHist(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(LplbRouteMapMultiHist)
    .InferShape(InferShapeLplbRouteMapMultiHist)
    .InferDataType(InferDataTypeLplbRouteMapMultiHist);
