/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PTA_NPU_OP_API_COMMON_INC_LEVEL0_OP_GDN_FUSED_RECURRENT_QUANT
#define PTA_NPU_OP_API_COMMON_INC_LEVEL0_OP_GDN_FUSED_RECURRENT_QUANT

#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"

namespace l0op {
const aclTensor *GdnFusedRecurrentQuant(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                                        const aclTensor *beta, aclTensor *stateRef, aclTensor *stateScaleRef,
                                        const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
                                        const aclTensor *g, const aclTensor *gk, const aclTensor *numAcceptedTokens,
                                        float scaleValue, aclOpExecutor *executor);
}

#endif // PTA_NPU_OP_API_COMMON_INC_LEVEL0_OP_GDN_FUSED_RECURRENT_QUANT
