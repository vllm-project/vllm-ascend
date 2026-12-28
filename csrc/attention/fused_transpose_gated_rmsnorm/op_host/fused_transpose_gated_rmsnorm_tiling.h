// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedTransposeGatedRmsnormTilingData)
TILING_DATA_FIELD_DEF(int32_t, tpSize);
TILING_DATA_FIELD_DEF(int32_t, capacity);
TILING_DATA_FIELD_DEF(int32_t, tokens);
TILING_DATA_FIELD_DEF(int32_t, rankHeads);
TILING_DATA_FIELD_DEF(int32_t, chunksPerRank);
TILING_DATA_FIELD_DEF(int32_t, tokensPerChunk);
TILING_DATA_FIELD_DEF(int32_t, gateStride);
TILING_DATA_FIELD_DEF(float, eps);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FusedTransposeGatedRmsnorm, FusedTransposeGatedRmsnormTilingData)
}  // namespace optiling
