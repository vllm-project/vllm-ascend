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
 * \file moe_gating_top_k_hash_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/moe_gating_top_k_hash_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef MOE_GATING_TOP_K_HASH_TILING_DATA_H
#define MOE_GATING_TOP_K_HASH_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct MoeGatingTopKHashTilingData {
    int64_t needCoreNum;
    int64_t rowCount;
    int64_t perCoreRowCount;
    int64_t lastCoreRowCount;
    int64_t expertCount;
    int64_t addBias;
    int64_t addBiasVl;
    int64_t k;
    int64_t kGroup;
    int64_t groupCount;
    int64_t perGroupExpertCount;
    int64_t perGroupExpertCountAlign;
    int64_t groupSelectMode;
    int64_t renorm;
    int64_t normType;
    int64_t outFlag;
    int64_t hashFlag;
    int64_t imageSentinelLo;
    int64_t imageSentinelCount;
    int64_t vmsCount;
    float routedScalingFactor;
    float eps;
    int64_t calTmpBufUbSize;
};
#pragma pack()

#endif  // MOE_GATING_TOP_K_HASH_TILING_DATA_H
