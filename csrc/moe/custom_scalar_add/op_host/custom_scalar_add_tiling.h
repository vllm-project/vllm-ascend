#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(CustomScalarAddTilingData)
    TILING_DATA_FIELD_DEF(int64_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);
    TILING_DATA_FIELD_DEF(float, value);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CustomScalarAdd, CustomScalarAddTilingData)
}
