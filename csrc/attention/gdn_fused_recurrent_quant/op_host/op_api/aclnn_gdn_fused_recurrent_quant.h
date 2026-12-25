/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_ACLNN_GDN_FUSED_RECURRENT_QUANT_H
#define OP_API_ACLNN_GDN_FUSED_RECURRENT_QUANT_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief One fused GDN decode recurrent step over the int8 state pool.
 *
 * The state (int8) and state_scale (fp32) pools are updated in place; the
 * attnOut tensor receives the bf16 attention output [T, Nv, Dv].
 *
 * @param [in] query: bf16 [T, N, Dk]
 * @param [in] key: bf16 [T, N, Dk]
 * @param [in] value: bf16 [T, Nv, Dv]
 * @param [in] beta: bf16 [T, Nv]
 * @param [in,out] stateRef: int8 [sBlock, Nv, Dv, Dk], updated in place
 * @param [in,out] stateScaleRef: fp32 [sBlock, Nv, Dv, 1], updated in place
 * @param [in] actualSeqLengths: int32 [B + 1]
 * @param [in] ssmStateIndices: int32 [T]
 * @param [in] gOptional: fp32 [T, Nv] or null
 * @param [in] gkOptional: fp32 or null (unused by this kernel)
 * @param [in] numAcceptedTokensOptional: int32 or null
 * @param [in] scaleValue: attention scale (double per the generated C API)
 * @param [out] attnOut: bf16 [T, Nv, Dv]
 * @param [out] workspaceSize: workspace size
 * @param [out] executor: op executor
 * @return aclnnStatus
 */
__attribute__((visibility("default"))) aclnnStatus aclnnGdnFusedRecurrentQuantGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *beta, aclTensor *stateRef,
    aclTensor *stateScaleRef, const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
    const aclTensor *gOptional, const aclTensor *gkOptional, const aclTensor *numAcceptedTokensOptional,
    double scaleValue, const aclTensor *attnOut, uint64_t *workspaceSize, aclOpExecutor **executor);

/**
 * @brief Run the prepared GdnFusedRecurrentQuant executor on a stream.
 * @param [in] workspace: addr of workspace
 * @param [in] workspaceSize: workspace size
 * @param [in] executor: op executor
 * @param [in] stream: acl stream
 * @return aclnnStatus
 */
__attribute__((visibility("default"))) aclnnStatus aclnnGdnFusedRecurrentQuant(void *workspace,
                                                                               uint64_t workspaceSize,
                                                                               aclOpExecutor *executor,
                                                                               aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_ACLNN_GDN_FUSED_RECURRENT_QUANT_H
