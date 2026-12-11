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
 * \file indexer_compress_epilog_v2_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/indexer_compress_epilog_v2_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef INDEXER_COMPRESS_EPILOG_V2_TILING_DATA_H
#define INDEXER_COMPRESS_EPILOG_V2_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct IndexerCompressEpilogV2TilingData {
    int64_t d;
    int64_t cacheBs;
    int64_t scaleCol;
    int64_t rowOfFormerBlock;
    int64_t rowOfTailBlock;
    int64_t rowLoopOfFormerBlock;
    int64_t rowLoopOfTailBlock;
    int64_t rowFactor;
    int64_t tailRowFactorOfFormerBlock;
    int64_t tailRowFactorOfTailBlock;
    int64_t blockStride;
};
#pragma pack()

#endif  // INDEXER_COMPRESS_EPILOG_V2_TILING_DATA_H
