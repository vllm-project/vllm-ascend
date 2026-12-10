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
 * \file msa_index_score_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/msa_index_score_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef MSA_INDEX_SCORE_TILING_DATA_H
#define MSA_INDEX_SCORE_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct MsaIndexScoreTilingData {
    uint32_t batch;
    uint32_t totalQ;
    uint32_t numQHeads;
    uint32_t numKvHeads;
    uint32_t gqaGroup;
    uint32_t headDim;
    uint32_t blockSize;
    uint32_t maxBlocksPerBatch;
    uint32_t scoreBlockStride;
    uint32_t usedCoreNum;
    uint32_t isQuant;
    uint32_t sparseMode;
    uint32_t initBlocks;
    uint32_t localBlocks;
    uint32_t numPages;
    uint32_t strideQt;
    uint32_t strideQn;
    uint32_t strideKvBlock;
    uint32_t strideKvToken;
    uint32_t strideScalePage;
    uint32_t strideScaleHead;
    uint32_t strideOutHead;
    uint32_t strideOutToken;
    uint32_t kScratchOffsetElems;
    uint32_t keyLayout;
    uint32_t totalK;
};
#pragma pack()

#endif  // MSA_INDEX_SCORE_TILING_DATA_H
