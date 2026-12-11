// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef MLA_PROLOG_NORM_SERIAL_TILING_H
#define MLA_PROLOG_NORM_SERIAL_TILING_H

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MlaPrologNormSerialTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, slots);
TILING_DATA_FIELD_DEF(uint32_t, coreRowAlign);
TILING_DATA_FIELD_DEF(uint32_t, hasCache);
TILING_DATA_FIELD_DEF(uint32_t, pagedFlag);
TILING_DATA_FIELD_DEF(uint32_t, ropeFlag);
TILING_DATA_FIELD_DEF(uint32_t, clipFlag);
TILING_DATA_FIELD_DEF(uint32_t, smoothFlag);
TILING_DATA_FIELD_DEF(float, epsQ);
TILING_DATA_FIELD_DEF(float, epsKv);
TILING_DATA_FIELD_DEF(float, qcQrScale);
TILING_DATA_FIELD_DEF(float, kcScale);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlaPrologNormSerial, MlaPrologNormSerialTilingData)
} // namespace optiling

#endif // MLA_PROLOG_NORM_SERIAL_TILING_H
