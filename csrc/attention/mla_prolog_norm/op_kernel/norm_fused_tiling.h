// SPDX-License-Identifier: Apache-2.0
#ifndef MLA_PROLOG_SERIAL_NORM_FUSED_DEVICE_TILING_H
#define MLA_PROLOG_SERIAL_NORM_FUSED_DEVICE_TILING_H
#include <cstdint>
struct MlaPrologSerialNormFusedTilingData {
    uint32_t quantFlag, kvMode, rows, slots, blockSize, tileSize;
    uint32_t kvDtype, krDtype, clipFlag, smoothFlag;
    float epsQ, epsKv;
    uint32_t cacheMode;
    float qcQrScale, kcScale;
    uint32_t ropeFlag;
};
#endif
