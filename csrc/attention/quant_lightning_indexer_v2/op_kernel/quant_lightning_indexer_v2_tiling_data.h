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
 * \file quant_lightning_indexer_v2_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/quant_lightning_indexer_v2_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef QUANT_LIGHTNING_INDEXER_V2_TILING_DATA_H
#define QUANT_LIGHTNING_INDEXER_V2_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct QLIV2TilingData {
    uint32_t bSize;
    uint32_t n2Size;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t sparseCount;
    uint32_t usedCoreNum;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t sparseMode;
    uint32_t cmpRatio;
    uint32_t returnValue;
    int32_t maxSeqlenQ;
    uint32_t keyStride0;
    uint32_t keyDequantScaleStride0;
    uint32_t quantMode;
    uint32_t candidateMode;
    uint32_t candidateTopkBlocks;
    uint32_t candidateBlockSize;
    uint8_t QLIV2TilingData_PH[4];
};
#pragma pack()

#endif  // QUANT_LIGHTNING_INDEXER_V2_TILING_DATA_H
