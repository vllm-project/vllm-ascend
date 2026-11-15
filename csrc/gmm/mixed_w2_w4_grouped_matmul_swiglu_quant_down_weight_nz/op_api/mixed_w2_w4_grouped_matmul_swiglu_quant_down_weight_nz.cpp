/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz);

aclTensor* MixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t swigluVariant, aclTensor* output, aclTensor* intermediateScale,
    aclOpExecutor* executor)
{
    L0_DFX(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz, x, gateUpWeight, gateUpWeightAux, gateUpNormScale,
           downWeight, downWeightAux, downNormScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4,
           swigluVariant, output, intermediateScale);
    if (executor == nullptr || output == nullptr || intermediateScale == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "executor and output must not be nullptr");
        return nullptr;
    }

    auto ret = INFER_SHAPE(
        MixedW2W4GroupedMatmulSwigluQuantDownWeightNz,
        OP_INPUT(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux, downNormScale,
                 xScale, groupList, isGateUpWeightW4, isDownWeightW4),
        OP_OUTPUT(output, intermediateScale), OP_ATTR(swigluVariant));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "InferShape failed for MixedW2W4GroupedMatmulSwigluQuantDownWeightNz");
        return nullptr;
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MixedW2W4GroupedMatmulSwigluQuantDownWeightNz,
        OP_INPUT(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux, downNormScale,
                 xScale, groupList, isGateUpWeightW4, isDownWeightW4),
        OP_OUTPUT(output, intermediateScale), OP_ATTR(swigluVariant));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "failed to add MixedW2W4GroupedMatmulSwigluQuantDownWeightNz to launcher list");
        return nullptr;
    }
    return output;
}
} // namespace l0op
