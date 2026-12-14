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
 * \file transpose_kv_cache_by_block_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/transpose_kv_cache_by_block_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef TRANSPOSE_KV_CACHE_BY_BLOCK_TILING_DATA_H
#define TRANSPOSE_KV_CACHE_BY_BLOCK_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct TransposeKvCacheByBlockTilingData {
    uint32_t blockNum;
    uint32_t blockSize;
    uint32_t headNum;
    uint32_t headDim;
    uint32_t splitNum;
    uint32_t layerNum;
    uint64_t kBlockStride;
    uint64_t vBlockStride;
    uint32_t useCoreNum;
    uint32_t blockPerCore;
    uint32_t tailCoreNum;
    uint32_t calBlockNum;
    uint32_t blockSizePerTime;
    uint32_t blockSizePerTimeTail;
    uint32_t blockSizeSplitNum;
    uint8_t TransposeKvCacheByBlockTilingData_PH[4];
};
#pragma pack()

#endif  // TRANSPOSE_KV_CACHE_BY_BLOCK_TILING_DATA_H
