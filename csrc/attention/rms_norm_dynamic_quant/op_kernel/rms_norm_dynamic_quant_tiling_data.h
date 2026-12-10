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
 * \file rms_norm_dynamic_quant_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/rms_norm_dynamic_quant_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef RMS_NORM_DYNAMIC_QUANT_TILING_DATA_H
#define RMS_NORM_DYNAMIC_QUANT_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct RmsNormDynamicQuantTilingData {
    uint64_t useCore;
    uint64_t numFirstDim;
    uint64_t numLastDim;
    uint64_t numLastDimAligned;
    uint64_t firstDimPerCore;
    uint64_t firstDimPerCoreTail;
    uint64_t firstDimPerLoop;
    uint64_t lastDimLoopNum;
    uint64_t lastDimSliceLen;
    uint64_t lastDimSliceLenTail;
    uint32_t smoothNum1;
    uint32_t smoothNum2;
    float epsilon;
    int32_t outQuant1Flag;
    int32_t outQuant2Flag;
    float avgFactor;
    uint32_t betaFlag;
    uint8_t RmsNormDynamicQuantTilingData_PH[4];
};
#pragma pack()

#endif  // RMS_NORM_DYNAMIC_QUANT_TILING_DATA_H
