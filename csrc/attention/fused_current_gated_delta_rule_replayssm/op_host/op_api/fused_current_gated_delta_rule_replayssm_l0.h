/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_L0_H
#define OP_API_FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_L0_H

#include "opdev/op_executor.h"

namespace l0op {

bool FusedCurrentGatedDeltaRuleReplayssm(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                                         const aclTensor *beta, aclTensor *stateRef, aclTensor *dWindowRef,
                                         aclTensor *kWindowRef, aclTensor *decayWindowRef,
                                         const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
                                         const aclTensor *bufStateIndices, const aclTensor *prevAcceptedTokens,
                                         const aclTensor *prevBank, const aclTensor *gOptional,
                                         const aclTensor *gkOptional, const aclTensor *aOptional,
                                         const aclTensor *aLogOptional, const aclTensor *dtBiasOptional,
                                         float scaleValue, bool useQkL2NormInKernel, bool useGateInKernel,
                                         bool useBetaSigmoidInKernel, aclTensor *out, aclOpExecutor *executor);

} // namespace l0op

#endif // OP_API_FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_L0_H
