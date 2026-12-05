// Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(KvFp4352QuantScatterVllmTilingData)
TILING_DATA_FIELD_DEF(int64_t, inputRows);
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);
TILING_DATA_FIELD_DEF(int64_t, cacheRows);
TILING_DATA_FIELD_DEF(int64_t, blockSize);
TILING_DATA_FIELD_DEF(int64_t, blockStride);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(KvFp4352QuantScatterVllm, KvFp4352QuantScatterVllmTilingData)
} // namespace optiling
