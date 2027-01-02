/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_current_gated_delta_rule_replayssm_l0.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(FusedCurrentGatedDeltaRuleReplayssm);

namespace {
void SetFusedOutNdShape(aclTensor *tensor)
{
    if (tensor == nullptr) {
        return;
    }
    const auto &viewShape = tensor->GetViewShape();
    tensor->SetStorageShape(viewShape);
    tensor->SetOriginalShape(viewShape);
    tensor->SetStorageFormat(Format::FORMAT_ND);
    tensor->SetOriginalFormat(Format::FORMAT_ND);
    tensor->SetViewFormat(Format::FORMAT_ND);
}
} // namespace

bool FusedCurrentGatedDeltaRuleReplayssm(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                                         const aclTensor *beta, aclTensor *stateRef, aclTensor *dWindowRef,
                                         aclTensor *kWindowRef, aclTensor *decayWindowRef,
                                         const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
                                         const aclTensor *bufStateIndices, const aclTensor *prevAcceptedTokens,
                                         const aclTensor *prevBank, const aclTensor *gOptional,
                                         const aclTensor *gkOptional, const aclTensor *aOptional,
                                         const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
                                         float scaleValue, bool useQkL2NormInKernel, bool useGateInKernel,
                                         bool useBetaSigmoidInKernel, aclTensor *out, aclOpExecutor *executor)
{
    L0_DFX(FusedCurrentGatedDeltaRuleReplayssm, query, key, value, beta, stateRef, dWindowRef, kWindowRef,
           decayWindowRef, actualSeqLengths, ssmStateIndices, bufStateIndices, prevAcceptedTokens, prevBank, gOptional,
           gkOptional, aOptional, aLogOptional, dtBiasOptional, scaleValue, useQkL2NormInKernel, useGateInKernel,
           useBetaSigmoidInKernel);

    const bool outDirect = IsContiguous(out) && (out->GetViewOffset() == 0);
    if (outDirect) {
        SetFusedOutNdShape(out);
    }

    aclTensor *outInfer = executor->AllocTensor(DataType::DT_BF16, Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *stateOutInfer = executor->AllocTensor(stateRef->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *dOutInfer = executor->AllocTensor(DataType::DT_FLOAT16, Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *kOutInfer = executor->AllocTensor(DataType::DT_FLOAT16, Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *decOutInfer = executor->AllocTensor(DataType::DT_FLOAT, Format::FORMAT_ND, Format::FORMAT_ND);
    OP_CHECK(outInfer != nullptr && stateOutInfer != nullptr && dOutInfer != nullptr && kOutInfer != nullptr &&
                 decOutInfer != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocTensor failed."), return false);

    auto ret = INFER_SHAPE(
        FusedCurrentGatedDeltaRuleReplayssm,
        OP_INPUT(query, key, value, beta, stateRef, dWindowRef, kWindowRef, decayWindowRef, actualSeqLengths,
                 ssmStateIndices, bufStateIndices, prevAcceptedTokens, prevBank, gOptional, gkOptional, aOptional,
                 aLogOptional, dtBiasOptional),
        OP_OUTPUT(outInfer, stateOutInfer, dOutInfer, kOutInfer, decOutInfer),
        OP_ATTR(scaleValue, useQkL2NormInKernel, useGateInKernel, useBetaSigmoidInKernel));
    OP_CHECK_INFERSHAPE(ret != ACLNN_SUCCESS, return false, "FusedCurrentGatedDeltaRuleReplayssm InferShape failed.");

    aclTensor *outLaunch = outDirect ? out : outInfer;

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FusedCurrentGatedDeltaRuleReplayssm,
        OP_INPUT(query, key, value, beta, stateRef, dWindowRef, kWindowRef, decayWindowRef, actualSeqLengths,
                 ssmStateIndices, bufStateIndices, prevAcceptedTokens, prevBank, gOptional, gkOptional, aOptional,
                 aLogOptional, dtBiasOptional),
        OP_OUTPUT(outLaunch, stateRef, dWindowRef, kWindowRef, decayWindowRef),
        OP_ATTR(scaleValue, useQkL2NormInKernel, useGateInKernel, useBetaSigmoidInKernel));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return false,
                                         "FusedCurrentGatedDeltaRuleReplayssm ADD_TO_LAUNCHER_LIST_AICORE failed.");

    if (!outDirect && l0op::ViewCopy(outLaunch, out, executor) == nullptr) {
        return false;
    }
    return true;
}

} // namespace l0op
