// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HisparseResolvePlanTilingData)
TILING_DATA_FIELD_DEF(uint64_t, rows);
TILING_DATA_FIELD_DEF(uint64_t, numStates);
TILING_DATA_FIELD_DEF(uint64_t, sourceCols);
TILING_DATA_FIELD_DEF(uint64_t, residentCols);
TILING_DATA_FIELD_DEF(uint64_t, logicalStride);
TILING_DATA_FIELD_DEF(uint64_t, sourceStride);
TILING_DATA_FIELD_DEF(uint64_t, residentStride);
TILING_DATA_FIELD_DEF(uint64_t, hotStride);
TILING_DATA_FIELD_DEF(uint64_t, attentionStride);
TILING_DATA_FIELD_DEF(uint64_t, hostRows);
TILING_DATA_FIELD_DEF(uint64_t, hotRows);
TILING_DATA_FIELD_DEF(uint64_t, attentionBlockStride);
TILING_DATA_FIELD_DEF(uint64_t, requests);
TILING_DATA_FIELD_DEF(uint64_t, slots64);
TILING_DATA_FIELD_DEF(uint64_t, hasWrites);
TILING_DATA_FIELD_DEF(uint64_t, ubBytes);
TILING_DATA_FIELD_DEF(uint64_t, capacity);
TILING_DATA_FIELD_DEF(uint64_t, coresPerRequest);
TILING_DATA_FIELD_DEF(uint64_t, overlap);
TILING_DATA_FIELD_DEF(uint64_t, maxUnionRows);
TILING_DATA_FIELD_DEF(int64_t, residentNullBlock);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HisparseResolvePlan, HisparseResolvePlanTilingData)

struct HisparseResolvePlanCompileInfo {};
}  // namespace optiling
