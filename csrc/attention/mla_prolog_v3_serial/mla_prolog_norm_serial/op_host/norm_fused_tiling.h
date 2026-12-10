// SPDX-License-Identifier: Apache-2.0
#ifndef MLA_PROLOG_SERIAL_NORM_FUSED_TILING_H
#define MLA_PROLOG_SERIAL_NORM_FUSED_TILING_H
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(MlaPrologSerialNormFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, quantFlag);
TILING_DATA_FIELD_DEF(uint32_t, kvMode);
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, slots);
TILING_DATA_FIELD_DEF(uint32_t, blockSize);
TILING_DATA_FIELD_DEF(uint32_t, tileSize);
TILING_DATA_FIELD_DEF(uint32_t, kvDtype);
TILING_DATA_FIELD_DEF(uint32_t, krDtype);
TILING_DATA_FIELD_DEF(uint32_t, clipFlag);
TILING_DATA_FIELD_DEF(uint32_t, smoothFlag);
TILING_DATA_FIELD_DEF(float, epsQ);
TILING_DATA_FIELD_DEF(float, epsKv);
TILING_DATA_FIELD_DEF(uint32_t, cacheMode);
TILING_DATA_FIELD_DEF(float, qcQrScale);
TILING_DATA_FIELD_DEF(float, kcScale);
TILING_DATA_FIELD_DEF(uint32_t, ropeFlag);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MlaPrologNormSerial, MlaPrologSerialNormFusedTilingData)
} // namespace optiling
#endif
