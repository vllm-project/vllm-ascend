/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_TILING_DATA_H
#define FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_TILING_DATA_H

#include <cstdint>

namespace FusedCurrentGatedDeltaRuleReplayssm {

constexpr uint64_t FUSED_TILING_KEY_BF16_STATE = 0UL;
constexpr uint64_t FUSED_TILING_KEY_FP32_STATE = 1UL;
constexpr uint64_t FUSED_TILING_KEY_BF16_FAST_GDN = 2UL;
constexpr uint64_t FUSED_TILING_KEY_FP32_FAST_GDN = 3UL;

constexpr uint32_t FUSED_DECAY_MODE_NONE = 0U;
constexpr uint32_t FUSED_DECAY_MODE_SCALAR = 1U;
constexpr uint32_t FUSED_DECAY_MODE_VECTOR = 2U;

#pragma pack(push, 8)
struct alignas(8) FusedCurrentGatedDeltaRuleReplayssmTilingData {
    uint32_t vectorCoreNum;
    uint32_t ubTotalBytes;
    uint32_t ubTmpBytes;
    uint32_t t;
    uint32_t nk;
    uint32_t dk;
    uint32_t nv;
    uint32_t dv;
    uint32_t sBlockNum;
    uint32_t bufSlots;
    uint32_t windowLen;
    uint32_t b;
    uint32_t vStep;
    uint32_t numVTiles;
    uint32_t totalTasks;
    uint32_t workMatElems;
    uint32_t stateBufNum;
    float scale;
    uint32_t hasG;
    uint32_t hasGk;
    uint32_t decayMode;
    uint32_t dotRowChunk;
    uint32_t useQkL2Norm;
    uint32_t useGateInKernel;
    uint32_t useBetaSigmoid;
    uint32_t dtBiasFp32;
    uint64_t stateStride0;
    uint64_t stateStride1;
    uint64_t qStride0;
    uint64_t kStride0;
    uint64_t vStride0;
    uint64_t betaStride0;
    uint64_t aStride0;
};
#pragma pack(pop)

} // namespace FusedCurrentGatedDeltaRuleReplayssm

#endif // FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_TILING_DATA_H
