#pragma once
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(CustomA3TransposeTilingData)
 TILING_DATA_FIELD_DEF(int64_t,total);
 TILING_DATA_FIELD_DEF(int64_t,dim0);
 TILING_DATA_FIELD_DEF(int64_t,dim1);
 TILING_DATA_FIELD_DEF(int64_t,dim2);
 TILING_DATA_FIELD_DEF(uint32_t,tile);
 TILING_DATA_FIELD_DEF(float,lower);
 TILING_DATA_FIELD_DEF(float,upper);
 TILING_DATA_FIELD_DEF(int64_t,lowerI);
 TILING_DATA_FIELD_DEF(int64_t,upperI);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CustomA3Transpose,CustomA3TransposeTilingData)
}
