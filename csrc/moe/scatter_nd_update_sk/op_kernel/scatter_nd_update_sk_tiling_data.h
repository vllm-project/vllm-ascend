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
 * \file scatter_nd_update_sk_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in
 *        op_host/scatter_nd_update_sk_tiling.h. Field order and 8-byte layout must stay identical.
 */
#ifndef SCATTER_ND_UPDATE_SK_TILING_DATA_H
#define SCATTER_ND_UPDATE_SK_TILING_DATA_H

#include <cstdint>

constexpr uint64_t SCATTER_ND_UPDATE_SK_MAX_DIM_NUM = 8;

#pragma pack(1)
struct ScatterNdUpdateSkScatterTiling {
    uint64_t scatterLength;
    uint64_t tailRow;
    uint64_t frontRow;
    uint64_t frontNum;
    uint64_t tailNum;
    uint64_t ubLengthForUpdates;
    uint64_t scatterAlignLength;
    uint64_t formDim;
    uint64_t copyRow;
    uint64_t scatterTileNum;
    uint64_t scatterTileLength;
    uint64_t scatterTileTail;
    uint64_t scatterTileAlignLength;
};

struct ScatterNdUpdateSkLinearIndexTiling {
    uint64_t coreNum;
    uint64_t ubSize;
    uint64_t indexDim;
    uint64_t blockLength;
    uint64_t blockNum;
    uint64_t blockRemainLength;
    uint64_t tailBlockNum;
    uint64_t frontBlockNum;
    uint64_t frontCoreNum;
    uint64_t tailCoreNum;
    uint64_t sortWorkspace;
    uint64_t indicesMask[SCATTER_ND_UPDATE_SK_MAX_DIM_NUM];
    uint64_t isInt64Indices;
    uint64_t needLargeIndexKernel;
};

struct ScatterNdUpdateSkViewTiling {
    uint64_t isViewStride0;
    uint64_t varStride0Elements;
    uint64_t firstDimStrideRows;
};

struct ScatterNdUpdateSkHpTiling {
    uint64_t hpCoreNum;
    uint64_t hpFrontIndexNum;
    uint64_t hpTailIndexNum;
    uint64_t hpFrontCoreNum;
    uint64_t hpTailCoreNum;
    uint64_t hpIndexTileLength;
    uint64_t hpScatterTileLength;
    uint64_t hpScatterTileNum;
    uint64_t hpScatterTileTail;
    uint64_t hpRowBytesAligned;
    uint64_t hpRowsPerBatch;
};

struct ScatterNdUpdateSkArch22TilingData {
    ScatterNdUpdateSkScatterTiling scatterTiling;
    ScatterNdUpdateSkLinearIndexTiling linearIndexTiling;
    ScatterNdUpdateSkHpTiling hpTiling;
    ScatterNdUpdateSkViewTiling viewTiling;
};
#pragma pack()

#endif // SCATTER_ND_UPDATE_SK_TILING_DATA_H
