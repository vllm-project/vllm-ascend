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
 * \file inplace_partial_rotary_mul_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/inplace_partial_rotary_mul_tiling.h.
 *        The host side BEGIN_TILING_DATA_DEF only exists in op_host, so the kernel needs its own
 *        definition of the exact same layout (every field is int64_t, so the struct is naturally
 *        8-byte aligned and no padding is required).
 */
#ifndef INPLACE_PARTIAL_ROTARY_MUL_TILING_DATA_H
#define INPLACE_PARTIAL_ROTARY_MUL_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct RopeRegbaseTilingData {
    int64_t B;
    int64_t CosB;
    int64_t S;
    int64_t D;
    int64_t N;
    int64_t blockNumB;
    int64_t blockFactorB;
    int64_t blockNumS;
    int64_t blockFactorS;
    int64_t ubLoopNumS;
    int64_t ubFactorS;
    int64_t ubTailFactorS;
    int64_t ubLoopNumB;
    int64_t ubFactorB;
    int64_t ubTailFactorB;
    int64_t ubLoopNumN;
    int64_t ubFactorN;
    int64_t ubTailFactorN;
    int64_t rotaryMode;
    int64_t dAlign;
    int64_t dSplitCoef;
    int64_t blockNumBS;
    int64_t blockFactorBS;
    int64_t blockTailBS;
    int64_t blockNumN;
    int64_t blockFactorN;
    int64_t blockTailN;
    int64_t ubFactorBS;
    int64_t sliceStart;
    int64_t sliceEnd;
    int64_t sliceLength;
    // A3
    int64_t usedCoreNum;
    int64_t numHead;
    int64_t headDim;
    int64_t allHeadDim;
    int64_t coreTUbLoopTime;
    int64_t coreBUbLoopTime;
    int64_t coreTUbLoopTail;
    int64_t coreBUbLoopTail;
    int64_t ubFactor;
    int64_t start;
    int64_t blockFactor;
    // A3 主线
    int64_t batchSize;
    int64_t seqLen;
    int64_t numHeads;
    int64_t frontCoreNum;
    int64_t tailCoreNum;
    int64_t coreCalcNum;
    int64_t coreCalcTail;
    int64_t ubCalcNum;
    int64_t ubCalcLoop;
    int64_t ubCalcTail;
    int64_t ubCalcTailNum;
    int64_t ubCalcTailLoop;
    int64_t ubCalcTailTail;
    int64_t ubCalcBNum;
    int64_t ubCalcBLoop;
    int64_t ubCalcBTail;
    int64_t ubCalcNNum;
    int64_t ubCalcNLoop;
    int64_t ubCalcNTail;
    int64_t negateSin;
};
#pragma pack()

#endif  // INPLACE_PARTIAL_ROTARY_MUL_TILING_DATA_H
