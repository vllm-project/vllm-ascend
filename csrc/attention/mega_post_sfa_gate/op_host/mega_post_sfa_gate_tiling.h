// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MegaPostSfaGateTilingData)
TILING_DATA_FIELD_DEF(uint32_t, tLocal);
TILING_DATA_FIELD_DEF(uint32_t, tpSize);
TILING_DATA_FIELD_DEF(uint32_t, chunkSize);
TILING_DATA_FIELD_DEF(uint32_t, gateCap);
TILING_DATA_FIELD_DEF(uint32_t, oCap);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MegaPostSfaGate, MegaPostSfaGateTilingData)
}  // namespace optiling
