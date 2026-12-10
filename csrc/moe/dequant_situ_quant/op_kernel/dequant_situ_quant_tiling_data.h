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
 * \file dequant_situ_quant_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/dequant_situ_quant_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef DEQUANT_SITU_QUANT_TILING_DATA_H
#define DEQUANT_SITU_QUANT_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct DequantSituQuantTilingData {
    uint32_t is32BAligned;
    uint32_t isDoubleBuffer;
    uint64_t rowLen;
    uint64_t colLen;
    uint32_t baseRowLen;
    uint32_t baseColLen;
    uint32_t activateLeft;
    uint32_t dequantBiasIsEmpty;
    uint32_t quantScaleIsEmpty;
    uint32_t quantOffsetIsEmpty;
    uint32_t quantIsOne;
    uint32_t usedCoreNum;
    int64_t quantType;
    float beta;
    float linearBeta;
    uint32_t expertNum;
    uint32_t hasGroupIndex;
    uint32_t hasActivationScale;
    uint32_t isPreDequantized;
    uint32_t inputWidth;
    uint32_t outputWidth;
};
#pragma pack()

#endif  // DEQUANT_SITU_QUANT_TILING_DATA_H
