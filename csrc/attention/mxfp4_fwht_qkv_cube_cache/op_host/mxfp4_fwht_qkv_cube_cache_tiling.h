// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Mxfp4FwhtQkvCubeCacheTilingData)
TILING_DATA_FIELD_DEF(uint64_t, page_stride_bytes);
TILING_DATA_FIELD_DEF(uint64_t, slot_capacity);
TILING_DATA_FIELD_DEF(uint32_t, tokens);
TILING_DATA_FIELD_DEF(uint32_t, q_heads);
TILING_DATA_FIELD_DEF(uint32_t, kv_heads);
TILING_DATA_FIELD_DEF(uint32_t, core_split);
TILING_DATA_FIELD_DEF(uint32_t, sparse_core_split);
TILING_DATA_FIELD_DEF(uint32_t, flags);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Mxfp4FwhtQkvCubeCache, Mxfp4FwhtQkvCubeCacheTilingData)
}  // namespace optiling
