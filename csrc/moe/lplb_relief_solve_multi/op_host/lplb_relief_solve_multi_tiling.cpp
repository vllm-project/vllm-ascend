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
 * \file lplb_relief_solve_multi_tiling.cpp
 * \brief
 */

#include "register/op_def_registry.h"
#include "../op_kernel/lplb_relief_solve_multi_tiling.h"

namespace optiling {

ge::graphStatus LplbReliefSolveMultiTilingFunc(gert::TilingContext *context)
{
    LplbReliefSolveMultiTilingData *tiling = context->GetTilingData<LplbReliefSolveMultiTilingData>();
    auto attrs = context->GetAttrs();
    tiling->g = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(0));
    tiling->E = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(1));
    tiling->entries = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(2));
    tiling->moves = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(3));
    tiling->nw = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(4));
    tiling->passes = static_cast<int32_t>(*attrs->GetAttrPointer<int64_t>(5));
    // The attrs carry capture-time maxima; the active geometry is read from
    // the device-side ``meta`` tensor (input 2, required) by the kernel.
    context->SetBlockDim(1);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

IMPL_OP_OPTILING(LplbReliefSolveMulti).Tiling(optiling::LplbReliefSolveMultiTilingFunc);
