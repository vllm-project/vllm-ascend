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
 * \file gdn_fused_recurrent_quant.cpp
 * \brief Level-0 launcher for the fused int8 GDN decode recurrent operator.
 *
 * The state and state_scale pools are updated in place: they are passed as
 * both OP_INPUT and OP_OUTPUT entries, matching the operator definition
 * (GdnFusedRecurrentQuant outputs attn/state/state_scale where the latter two
 * alias their input pools).
 */
#include "../gdn_fused_recurrent_quant.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GdnFusedRecurrentQuant);

const aclTensor *GdnFusedRecurrentQuant(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                                        const aclTensor *beta, aclTensor *stateRef, aclTensor *stateScaleRef,
                                        const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
                                        const aclTensor *g, const aclTensor *gk, const aclTensor *numAcceptedTokens,
                                        float scaleValue, aclOpExecutor *executor)
{
    L0_DFX(GdnFusedRecurrentQuant, query, key, value, beta, stateRef, stateScaleRef, actualSeqLengths,
           ssmStateIndices, g, gk, numAcceptedTokens, scaleValue);

    DataType outType = query->GetDataType();
    Format format = Format::FORMAT_ND;

    auto out = executor->AllocTensor(outType, format, format);

    OP_CHECK(out != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "out AllocTensor failed."),
             return nullptr);

    // infershape
    auto ret = INFER_SHAPE(
        GdnFusedRecurrentQuant,
        OP_INPUT(query, key, value, beta, stateRef, stateScaleRef, actualSeqLengths, ssmStateIndices, g, gk,
                 numAcceptedTokens),
        OP_OUTPUT(out, stateRef, stateScaleRef), OP_ATTR(scaleValue));
    OP_CHECK_INFERSHAPE(ret != ACLNN_SUCCESS, return nullptr, "GdnFusedRecurrentQuant InferShape failed.");

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        GdnFusedRecurrentQuant,
        OP_INPUT(query, key, value, beta, stateRef, stateScaleRef, actualSeqLengths, ssmStateIndices, g, gk,
                 numAcceptedTokens),
        OP_OUTPUT(out, stateRef, stateScaleRef), OP_ATTR(scaleValue));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr,
                                         "GdnFusedRecurrentQuant ADD_TO_LAUNCHER_LIST_AICORE failed.");

    return out;
}
} // namespace l0op
