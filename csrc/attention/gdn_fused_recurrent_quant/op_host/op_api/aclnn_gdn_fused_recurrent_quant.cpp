/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_gdn_fused_recurrent_quant.cpp
 * \brief L2 aclnn glue for the fused int8 GDN decode recurrent operator.
 *
 * Mirrors the generated aclnn wrapper's signature (see the vendored
 * aclnn_gdn_fused_recurrent_quant.h of the standalone op project): inputs are
 * made contiguous except the two in-place pools, which the kernel addresses
 * densely in its native layout.
 */
#include "aclnn_gdn_fused_recurrent_quant.h"
#include "../gdn_fused_recurrent_quant.h"

#include "securec.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
struct GdnFusedRecurrentQuantParams {
    // mandatory
    const aclTensor *query {nullptr};
    const aclTensor *key {nullptr};
    const aclTensor *value {nullptr};
    const aclTensor *beta {nullptr};
    aclTensor *state {nullptr};
    aclTensor *stateScale {nullptr};
    const aclTensor *actualSeqLengths {nullptr};
    const aclTensor *ssmStateIndices {nullptr};
    // optional
    const aclTensor *g {nullptr};
    const aclTensor *gk {nullptr};
    const aclTensor *numAcceptedTokens {nullptr};
    // attrs
    double scaleValue {1.0};
    // output
    const aclTensor *out {nullptr};
};

// support dtype: exactly one compile bin (bf16 activations, int8 state,
// fp32 scale, int32 indices, fp32 gates, bf16 out).
static const std::initializer_list<DataType> QKV_TYPE_SUPPORT_LIST = {DataType::DT_BF16};
static const std::initializer_list<DataType> STATE_TYPE_SUPPORT_LIST = {DataType::DT_INT8};
static const std::initializer_list<DataType> SCALE_TYPE_SUPPORT_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> BETA_TYPE_SUPPORT_LIST = {DataType::DT_BF16};
static const std::initializer_list<DataType> SEQ_LENS_TYPE_SUPPORT_LIST = {DataType::DT_INT32};
static const std::initializer_list<DataType> SSM_TYPE_SUPPORT_LIST = {DataType::DT_INT32};
static const std::initializer_list<DataType> G_TYPE_SUPPORT_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> ACC_TO_TYPE_SUPPORT_LIST = {DataType::DT_INT32};
static const std::initializer_list<DataType> OUT_TYPE_SUPPORT_LIST = {DataType::DT_BF16};

static inline bool CheckNotNull(const GdnFusedRecurrentQuantParams &params)
{
    OP_CHECK_NULL(params.query, return false);
    OP_CHECK_NULL(params.key, return false);
    OP_CHECK_NULL(params.value, return false);
    OP_CHECK_NULL(params.beta, return false);
    OP_CHECK_NULL(params.state, return false);
    OP_CHECK_NULL(params.stateScale, return false);
    OP_CHECK_NULL(params.actualSeqLengths, return false);
    OP_CHECK_NULL(params.ssmStateIndices, return false);
    OP_CHECK_NULL(params.out, return false);

    return true;
}

static inline bool CheckDtypeVaild(const GdnFusedRecurrentQuantParams &params)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(params.query, QKV_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.key, QKV_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.value, QKV_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.beta, BETA_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.state, STATE_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.stateScale, SCALE_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.actualSeqLengths, SEQ_LENS_TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(params.ssmStateIndices, SSM_TYPE_SUPPORT_LIST, return false);

    if (params.g != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(params.g, G_TYPE_SUPPORT_LIST, return false);
    }
    if (params.gk != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(params.gk, G_TYPE_SUPPORT_LIST, return false);
    }
    if (params.numAcceptedTokens != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(params.numAcceptedTokens, ACC_TO_TYPE_SUPPORT_LIST, return false);
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(params.out, OUT_TYPE_SUPPORT_LIST, return false);
    return true;
}

static aclnnStatus CheckParams(GdnFusedRecurrentQuantParams &params)
{
    CHECK_RET(CheckDtypeVaild(params), ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("GdnFusedRecurrentQuant check params success.");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnGdnFusedRecurrentQuantGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *beta, aclTensor *stateRef,
    aclTensor *stateScaleRef, const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
    const aclTensor *gOptional, const aclTensor *gkOptional, const aclTensor *numAcceptedTokensOptional,
    double scaleValue, const aclTensor *attnOut, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnGdnFusedRecurrentQuant,
                   DFX_IN(query, key, value, beta, stateRef, stateScaleRef, actualSeqLengths, ssmStateIndices,
                          gOptional, gkOptional, numAcceptedTokensOptional, scaleValue),
                   DFX_OUT(attnOut, stateRef, stateScaleRef));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    GdnFusedRecurrentQuantParams params {query,
                                         key,
                                         value,
                                         beta,
                                         stateRef,
                                         stateScaleRef,
                                         actualSeqLengths,
                                         ssmStateIndices,
                                         gOptional,
                                         gkOptional,
                                         numAcceptedTokensOptional,
                                         scaleValue,
                                         attnOut};

    CHECK_RET(CheckNotNull(params), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckParams(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    auto query_ = l0op::Contiguous(query, uniqueExecutor.get());
    auto key_ = l0op::Contiguous(key, uniqueExecutor.get());
    auto value_ = l0op::Contiguous(value, uniqueExecutor.get());
    auto beta_ = l0op::Contiguous(beta, uniqueExecutor.get());
    auto actualSeqLengths_ = l0op::Contiguous(actualSeqLengths, uniqueExecutor.get());
    auto ssmStateIndices_ = l0op::Contiguous(ssmStateIndices, uniqueExecutor.get());
    if (gOptional != nullptr) {
        gOptional = l0op::Contiguous(gOptional, uniqueExecutor.get());
    }
    if (gkOptional != nullptr) {
        gkOptional = l0op::Contiguous(gkOptional, uniqueExecutor.get());
    }
    if (numAcceptedTokensOptional != nullptr) {
        numAcceptedTokensOptional = l0op::Contiguous(numAcceptedTokensOptional, uniqueExecutor.get());
    }

    auto out_ = l0op::Contiguous(attnOut, uniqueExecutor.get());
    // stateRef / stateScaleRef are updated in place and stay in their native
    // dense layout (the torch wrapper rejects non-contiguous pools).
    auto outRet = l0op::GdnFusedRecurrentQuant(query_, key_, value_, beta_, stateRef, stateScaleRef, actualSeqLengths_,
                                               ssmStateIndices_, gOptional, gkOptional, numAcceptedTokensOptional,
                                               static_cast<float>(scaleValue), uniqueExecutor.get());
    if (outRet == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto ViewCopyResult = l0op::ViewCopy(outRet, out_, uniqueExecutor.get());
    if (ViewCopyResult == nullptr) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGdnFusedRecurrentQuant(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGdnFusedRecurrentQuant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
