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
 * \file dequant_swiglu_quant_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/dequant_swiglu_quant_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef DEQUANT_SWIGLU_QUANT_TILING_DATA_H
#define DEQUANT_SWIGLU_QUANT_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct DequantSwigluQuantBaseTilingData {
    int64_t inDimx;
    int64_t inDimy;
    int64_t outDimy;
    int64_t UbFactorDimx;
    int64_t UbFactorDimy;
    int64_t usedCoreNum;
    int64_t maxCoreNum;
    int64_t inGroupNum;
    int64_t hasBias;
    int64_t quantMode;
    int64_t actRight;
    int64_t quantScaleDtype;
    int64_t groupIndexDtype;
    int64_t needSmoothScale;
    int64_t biasDtype;
    int64_t speGroupType;
    int64_t activationScaleIsEmpty;
    int64_t quantIsOne;
    int64_t swigluMode;
    float clampLimit;
    float gluAlpha;
    float gluBias;
    uint8_t DequantSwigluQuantBaseTilingData_PH[4];
};
struct SwiGluTilingData {
    uint32_t is32BAligned;
    uint32_t isDoubleBuffer;
    uint64_t rowLen;
    uint64_t colLen;
    uint32_t baseRowLen;
    uint32_t baseColLen;
    uint32_t activateLeft;
    uint32_t biasIsEmpty;
    uint32_t quantScaleIsEmpty;
    uint32_t activateScaleIsEmpty;
    uint64_t swiColLen;
    uint64_t perRowLen;
    uint64_t modRowLen;
    uint32_t usedCoreNum;
    uint8_t SwiGluTilingData_PH[4];
};
#pragma pack()

#endif  // DEQUANT_SWIGLU_QUANT_TILING_DATA_H
