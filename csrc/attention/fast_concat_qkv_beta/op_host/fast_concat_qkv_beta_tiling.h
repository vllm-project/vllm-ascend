// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FastConcatQkvBetaTilingData)
TILING_DATA_FIELD_DEF(int32_t, rows);
TILING_DATA_FIELD_DEF(int32_t, qkvWidth);
TILING_DATA_FIELD_DEF(int32_t, betaWidth);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FastConcatQkvBeta, FastConcatQkvBetaTilingData)
}  // namespace optiling
