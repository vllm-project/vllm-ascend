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
 * \file swiglu_group_quant_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/swiglu_group_quant_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef SWIGLU_GROUP_QUANT_TILING_DATA_H
#define SWIGLU_GROUP_QUANT_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct SwigluGroupQuantTilingData {
    int64_t bs;
    int64_t d;
    int64_t splitD;
    int64_t scaleCol;
    int64_t rowOfFormerBlock;
    int64_t rowOfTailBlock;
    int64_t rowLoopOfFormerBlock;
    int64_t rowLoopOfTailBlock;
    int64_t rowFactor;
    int64_t tailRowFactorOfFormerBlock;
    int64_t tailRowFactorOfTailBlock;
    int64_t dLoop;
    int64_t dFactor;
    int64_t tailDFactor;
    int64_t roundScale;
    int64_t ue8m0Scale;
    int64_t outputOrigin;
    float clampValue;
    uint8_t hasClampValue_PH[4];
    int64_t hasClampValue;
    int64_t g;
    int64_t ubSize;
    int64_t gLoop;
    int64_t gFactor;
    int64_t tailGFactor;
    int64_t groupListType;
    int64_t coreNum;
};
#pragma pack()

#endif  // SWIGLU_GROUP_QUANT_TILING_DATA_H
