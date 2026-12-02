/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstdint>
#include <cstddef>

struct HcForwardMulSumTilingData {
    int64_t B;
    int64_t S;
    uint32_t M;
    uint32_t D;
    uint32_t R;
    uint32_t H;
    uint32_t C;
    uint32_t usedAic;
    uint32_t mTask;
    uint32_t taskNum;
    uint32_t L1M0;
    uint32_t L1N0;
    uint32_t L1M1;
    uint32_t L1N1;
    uint32_t szT;
    uint32_t useCombine;
    uint32_t hasGamma;
    uint32_t tilingKey;
    float eps;
    uint32_t smallN;
    uint32_t splitkFactor;
    uint32_t nConcat;
    uint32_t nWs;
    uint32_t nWsGate;
    uint32_t needBackward;
    uint32_t fuseCombine;
    uint32_t hasPrevInject;
    uint32_t wDownNAligned;
    uint32_t pad3;
};

using HcGatedResidualNzTilingData = HcForwardMulSumTilingData;

static_assert(offsetof(HcForwardMulSumTilingData, B) == 0);
static_assert(offsetof(HcForwardMulSumTilingData, S) == 8);
static_assert(offsetof(HcForwardMulSumTilingData, M) == 16);
static_assert(offsetof(HcForwardMulSumTilingData, pad3) == 120);
static_assert(sizeof(HcForwardMulSumTilingData) == 128);

constexpr uint64_t TILING_KEY_HC_NZ_SMALL_64 = 4ULL;
constexpr uint64_t TILING_KEY_HC_NZ_WAVE_128 = 6ULL;
constexpr uint64_t TILING_KEY_HC_NZ_DIRECT_512 = 7ULL;

inline uint32_t HcAlignUp(uint32_t x, uint32_t align)
{
    if (align == 0) {
        return x;
    }
    return (x + align - 1u) / align * align;
}

constexpr uint32_t HC_L1M_SMALL = 32;
constexpr uint32_t HC_C0_L1M_SMALL = 16;
constexpr uint32_t HC_C0_L1N0_SMALL = 24;
constexpr uint32_t HC_L1N0_LARGE = 320;
constexpr uint32_t HC_C1_L1N = 256;
constexpr uint32_t HC_L1N1 = HC_C1_L1N;
constexpr uint32_t HC_C0_L1K_SMALL_F16 = 512;
constexpr uint32_t HC_C0_L0K_SMALL = 128;
constexpr uint32_t HC_L1K0_SMALL_F16 = HC_C0_L1K_SMALL_F16;
constexpr uint32_t HC_L0K0_SMALL = HC_C0_L0K_SMALL;
constexpr uint32_t HC_C1_L1K_F16 = 160;

inline int64_t HcNzUserWorkspaceBytes(const HcForwardMulSumTilingData& t)
{
    const int64_t s0 = static_cast<int64_t>(t.M) * t.D * t.szT;
    const int64_t s1 = static_cast<int64_t>(t.M) * t.R * t.szT;
    const uint32_t gateCols = (t.useCombine != 0 && t.C > 0) ? t.C : 0u;
    const int64_t c0SlotBytes = static_cast<int64_t>(t.mTask) * (static_cast<int64_t>(t.R) + gateCols) * t.szT;
    const int64_t s2 = int64_t{2} * c0SlotBytes;
    const int64_t sSplitk =
        int64_t{2} * t.mTask * t.nWs * static_cast<int64_t>(sizeof(float)) * t.splitkFactor;
    const int64_t s3 = static_cast<int64_t>(t.M) * t.D * t.szT;
    return s0 + s1 + s2 + sSplitk + s3;
}
