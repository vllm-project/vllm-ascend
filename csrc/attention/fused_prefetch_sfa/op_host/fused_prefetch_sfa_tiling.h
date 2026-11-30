/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedPrefetchSFABaseParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, seqSize)
TILING_DATA_FIELD_DEF(uint32_t, qSeqSize)
TILING_DATA_FIELD_DEF(int64_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(float, scaleValue)
TILING_DATA_FIELD_DEF(uint32_t, nNumOfQInOneGroup)
TILING_DATA_FIELD_DEF(uint32_t, outputLayout)
TILING_DATA_FIELD_DEF(uint32_t, sparseMode)
TILING_DATA_FIELD_DEF(uint32_t, sparseBlockCount)
TILING_DATA_FIELD_DEF(int64_t, dSizeVInput)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsNull)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsKVNull)
TILING_DATA_FIELD_DEF(uint32_t, returnSoftmaxLse)
TILING_DATA_FIELD_DEF(uint64_t, prefetchHostAddress)
TILING_DATA_FIELD_DEF(uint64_t, prefetchStrideBytes)
TILING_DATA_FIELD_DEF(uint32_t, prefetchHostRows)
TILING_DATA_FIELD_DEF(uint32_t, prefetchHotRows)
TILING_DATA_FIELD_DEF(uint32_t, prefetchBlockRows)
TILING_DATA_FIELD_DEF(uint32_t, prefetchRows)
TILING_DATA_FIELD_DEF(uint32_t, prefetchTopK)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(FusedPrefetchSFABaseParamsMlaOp, FusedPrefetchSFABaseParamsMla)

BEGIN_TILING_DATA_DEF(FusedPrefetchSFASingleCoreParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(FusedPrefetchSFASingleCoreParamsMlaOp,
    FusedPrefetchSFASingleCoreParamsMla)

BEGIN_TILING_DATA_DEF(FusedPrefetchSFATilingDataMla)
TILING_DATA_FIELD_DEF_STRUCT(FusedPrefetchSFABaseParamsMla, baseParams);
TILING_DATA_FIELD_DEF_STRUCT(FusedPrefetchSFASingleCoreParamsMla, singleCoreParams);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(FusedPrefetchSFA, FusedPrefetchSFATilingDataMla)
}  // namespace optiling
