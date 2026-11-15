/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_H
#define ACLNN_MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t swigluVariant, aclTensor* output, aclTensor* intermediateScale,
    uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
