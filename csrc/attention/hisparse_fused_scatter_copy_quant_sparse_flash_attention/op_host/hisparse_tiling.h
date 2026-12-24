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
 * \file hisparse_tiling.h
 * \brief
 */

#ifndef HISPARSE_QUANT_SFA_TILING_H
#define HISPARSE_QUANT_SFA_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HisparseFusedScatterCopyQuantSparseFlashAttentionBaseParams)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, seqSize)
TILING_DATA_FIELD_DEF(uint32_t, qSeqSize)
TILING_DATA_FIELD_DEF(uint32_t, nNumOfQInOneGroup)
TILING_DATA_FIELD_DEF(uint32_t, sparseBlockCount)
TILING_DATA_FIELD_DEF(uint32_t, sparseMode)
TILING_DATA_FIELD_DEF(uint32_t, outputLayout)
TILING_DATA_FIELD_DEF(uint32_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsNull)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsKVNull)
TILING_DATA_FIELD_DEF(uint32_t, dSizeVInput)
TILING_DATA_FIELD_DEF(float, scaleValue)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(HisparseFusedScatterCopyQuantSparseFlashAttentionBaseParamsOp,
    HisparseFusedScatterCopyQuantSparseFlashAttentionBaseParams)

BEGIN_TILING_DATA_DEF(HisparseFusedScatterCopyQuantSparseFlashAttentionSingleCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(HisparseFusedScatterCopyQuantSparseFlashAttentionSingleCoreParamsOp,
    HisparseFusedScatterCopyQuantSparseFlashAttentionSingleCoreParams)

BEGIN_TILING_DATA_DEF(HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData)
TILING_DATA_FIELD_DEF_STRUCT(HisparseFusedScatterCopyQuantSparseFlashAttentionBaseParams, baseParams)
TILING_DATA_FIELD_DEF_STRUCT(HisparseFusedScatterCopyQuantSparseFlashAttentionSingleCoreParams, singleCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, sourceWidth)
TILING_DATA_FIELD_DEF(uint32_t, residentWidth)
TILING_DATA_FIELD_DEF(uint32_t, hotWidth)
TILING_DATA_FIELD_DEF(uint32_t, hbmPhysicalBlocks)
TILING_DATA_FIELD_DEF(uint32_t, dramPhysicalBlocks)
TILING_DATA_FIELD_DEF(uint32_t, blockShift)
TILING_DATA_FIELD_DEF(uint64_t, hbmPageStride)
TILING_DATA_FIELD_DEF(uint64_t, dramPageStride)
TILING_DATA_FIELD_DEF(uint64_t, sourceTableStride)
TILING_DATA_FIELD_DEF(uint64_t, residentTableStride)
TILING_DATA_FIELD_DEF(uint64_t, hotTableStride)
TILING_DATA_FIELD_DEF(int32_t, residentNullValue)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(HisparseFusedScatterCopyQuantSparseFlashAttention,
    HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData)
} // namespace optiling

#endif
