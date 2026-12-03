/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_ROUTE_H
#define MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_ROUTE_H

#include <cstdint>

// Ascend 950 separated-mode topology: one AIC and two AIVs per logical AI
// Core. Mode 4 synchronizes the AIC with one AIV; AIC flag IDs 0..15 map to
// AIV0 and 16..31 map to AIV1.
constexpr uint8_t kMixedW2W4AicAivSyncMode = 4;

// Each expert occupies one bit in a uint32_t GM bitmap. Expert i is stored in
// bit (i & 31) of word (i >> 5); false selects W2 and true selects W4.
__aicore__ inline bool MixedW2W4IsWeightW4(__gm__ uint32_t *is_weight_w4, uint64_t expert_id)
{
    const uint32_t word = is_weight_w4[expert_id >> 5];
    return ((word >> (expert_id & 31)) & 1U) != 0;
}

#endif
