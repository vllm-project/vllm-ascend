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
 * \file fused_quant_lightning_indexer_manage_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host
 *        tiling data defined in op_host/fused_quant_lightning_indexer_manage_tiling.h.
 */
#ifndef FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_TILING_DATA_H
#define FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct FusedQuantLightningIndexerManageTilingData {
    uint32_t bSize;
    uint32_t tSize;
    uint32_t s2Size;
    uint32_t usedCoreNum;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t poolSize;
    uint32_t n1Size;
    uint32_t cacheSlotsSize;
    uint32_t scheduleMode;
};
#pragma pack()

#endif  // FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_TILING_DATA_H
