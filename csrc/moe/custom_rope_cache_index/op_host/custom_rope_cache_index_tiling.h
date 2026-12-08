#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(CustomRopeCacheIndexTilingData)
    TILING_DATA_FIELD_DEF(int64_t, vocabulary);
    TILING_DATA_FIELD_DEF(int64_t, rowBytes);
    TILING_DATA_FIELD_DEF(int64_t, count);
    TILING_DATA_FIELD_DEF(uint32_t, indexTile);
    TILING_DATA_FIELD_DEF(uint32_t, copyTile);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CustomRopeCacheIndex, CustomRopeCacheIndexTilingData)
}
