#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(CustomIndexSliceTilingData)
    TILING_DATA_FIELD_DEF(int64_t, rows);
    TILING_DATA_FIELD_DEF(int64_t, columns);
    TILING_DATA_FIELD_DEF(int64_t, rowStride);
    TILING_DATA_FIELD_DEF(int64_t, offset);
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CustomIndexSlice, CustomIndexSliceTilingData)
}
