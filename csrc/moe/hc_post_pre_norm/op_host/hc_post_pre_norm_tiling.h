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
 * \file hc_post_pre_norm_tiling.h
 * \brief
 */

#ifndef HC_POST_PRE_NORM_TILING_H
#define HC_POST_PRE_NORM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HcPostPreNormTilingData)
TILING_DATA_FIELD_DEF(int64_t, bs);
TILING_DATA_FIELD_DEF(int64_t, hcMix);
TILING_DATA_FIELD_DEF(int64_t, hcMult);
TILING_DATA_FIELD_DEF(int64_t, d);
TILING_DATA_FIELD_DEF(int64_t, hcMultAlign);
TILING_DATA_FIELD_DEF(int64_t, rowOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, rowLoopOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, rowLoopOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, tailRowFactorOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, tailRowFactorOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, iterTimes);
TILING_DATA_FIELD_DEF(float, hcEps);
TILING_DATA_FIELD_DEF(float, normEps);
TILING_DATA_FIELD_DEF(int64_t, stage2RowFactor);
TILING_DATA_FIELD_DEF(int64_t, k);
TILING_DATA_FIELD_DEF(int64_t, kL1Size);
TILING_DATA_FIELD_DEF(int64_t, mL1Size);
TILING_DATA_FIELD_DEF(int64_t, cubeBlockDimK);
TILING_DATA_FIELD_DEF(int64_t, cvLoopKSize);
TILING_DATA_FIELD_DEF(int64_t, multCoreSplitKSize);
TILING_DATA_FIELD_DEF(int64_t, multCoreSplitMSize);
TILING_DATA_FIELD_DEF(int64_t, secondUsedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, cubeCoreNum);
TILING_DATA_FIELD_DEF(int64_t, stage1MFactor);
TILING_DATA_FIELD_DEF(int64_t, prePostCoreNum);
TILING_DATA_FIELD_DEF(int64_t, prePostRowOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, prePostRowLoopOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, prePostRowLoopOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, prePostRowFactor);
TILING_DATA_FIELD_DEF(int64_t, prePostTailRowFactorOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, prePostTailRowFactorOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, sinkhornUsedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, sinkhornRowOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, sinkhornRowLoopOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, sinkhornRowLoopOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, sinkhornRowFactor);
TILING_DATA_FIELD_DEF(int64_t, sinkhornTailRowFactorOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, sinkhornTailRowFactorOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, mixedInputOffset);
TILING_DATA_FIELD_DEF(float, inputNormEps);
TILING_DATA_FIELD_DEF(float, inputNormInvHidden);
END_TILING_DATA_DEF;
}  // namespace optiling

#endif  // HC_POST_PRE_NORM_TILING_H
