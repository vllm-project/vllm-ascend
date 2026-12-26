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
 * \file lplb_route_map_multi_hist_tiling.cpp
 * \brief
 */

#include "register/op_def_registry.h"
#include "../op_kernel/lplb_route_map_multi_hist_tiling.h"

namespace optiling {

ge::graphStatus LplbRouteMapMultiHistTilingFunc(gert::TilingContext *context)
{
    LplbRouteMapMultiHistTilingData *tiling =
        context->GetTilingData<LplbRouteMapMultiHistTilingData>();
    const gert::StorageShape *idsShape = context->GetInputShape(0);
    int32_t dataSz = 1;
    for (int i = 0; i < idsShape->GetStorageShape().GetDimNum(); i++) {
        dataSz *= idsShape->GetStorageShape().GetDim(i);
    }
    tiling->n = dataSz;
    auto attrs = context->GetAttrs();
    tiling->E = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(0));
    tiling->nw = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(1));
    context->SetBlockDim(24);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

IMPL_OP_OPTILING(LplbRouteMapMultiHist).Tiling(optiling::LplbRouteMapMultiHistTilingFunc);
