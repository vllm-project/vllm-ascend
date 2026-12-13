// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Mxfp4FwhtSimdOutTilingData)
TILING_DATA_FIELD_DEF(uint64_t, partition);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Mxfp4FwhtSimdOut, Mxfp4FwhtSimdOutTilingData)
}  // namespace optiling
