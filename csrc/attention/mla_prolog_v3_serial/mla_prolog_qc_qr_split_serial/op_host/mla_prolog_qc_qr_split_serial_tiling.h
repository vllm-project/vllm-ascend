// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef MLA_PROLOG_QC_QR_SPLIT_SERIAL_TILING_H
#define MLA_PROLOG_QC_QR_SPLIT_SERIAL_TILING_H

#include <cstdint>

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MlaPrologQcQrSplitSerialTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalTokens);
TILING_DATA_FIELD_DEF(uint32_t, numHeads);
TILING_DATA_FIELD_DEF(uint32_t, dimHead);
TILING_DATA_FIELD_DEF(uint32_t, dimRope);
TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
TILING_DATA_FIELD_DEF(uint32_t, tokenGroup);
TILING_DATA_FIELD_DEF(uint32_t, doRope);
TILING_DATA_FIELD_DEF(uint32_t, doDequant);
TILING_DATA_FIELD_DEF(uint32_t, headChunk);
TILING_DATA_FIELD_DEF(uint32_t, numHeadChunks);
TILING_DATA_FIELD_DEF(uint32_t, tokenTasks);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MlaPrologQcQrSplitSerial, MlaPrologQcQrSplitSerialTilingData)

struct MlaPrologQcQrSplitSerialCompileInfo {
    uint32_t aivNum{0};
    uint64_t ubSize{0};
};
} // namespace optiling

#endif // MLA_PROLOG_QC_QR_SPLIT_SERIAL_TILING_H
