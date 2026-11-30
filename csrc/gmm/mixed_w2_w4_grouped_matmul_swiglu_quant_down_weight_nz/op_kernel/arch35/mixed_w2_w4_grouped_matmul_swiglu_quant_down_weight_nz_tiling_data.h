/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_TILING_DATA_H
#define MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_TILING_DATA_H

#include <cstddef>
#include <cstdint>

namespace MixedW2W4GroupedMatmulSwigluQuantDownWeightNz {

constexpr uint64_t TILING_ALIGNMENT = 32;
constexpr uint64_t WORKSPACE_ALIGNMENT = 512;
constexpr uint64_t SYSTEM_WORKSPACE_BYTES = 16UL * 1024UL * 1024UL;

constexpr uint64_t GATE_W2_TILING_OFFSET = 128;
constexpr uint64_t GATE_W2_TILING_BYTES = 13 * sizeof(uint64_t);
constexpr uint64_t GATE_W4_TILING_OFFSET = 256;
constexpr uint64_t GATE_W4_TILING_BYTES = 640;
constexpr uint64_t DOWN_W2_TILING_OFFSET = 896;
constexpr uint64_t DOWN_W2_TILING_BYTES = 13 * sizeof(uint64_t);
constexpr uint64_t DOWN_W4_TILING_OFFSET = 1024;
constexpr uint64_t DOWN_W4_TILING_BYTES = 640;
constexpr uint64_t TILING_BYTES = 1664;

constexpr uint64_t TILING_MAGIC = 0x4D4F455732573441ULL; // "MOEW2W4A"
// Version 6 uses interleaved Gate/Up Post input and independent MX scale windows.
constexpr uint64_t TILING_VERSION = 6;

constexpr uint64_t STAGE_GATE_W2 = 1ULL << 0;
constexpr uint64_t STAGE_GATE_W4 = 1ULL << 1;
constexpr uint64_t STAGE_DOWN_W2 = 1ULL << 2;
constexpr uint64_t STAGE_DOWN_W4 = 1ULL << 3;
constexpr uint64_t STAGE_GATE_MASK = STAGE_GATE_W2 | STAGE_GATE_W4;
constexpr uint64_t STAGE_DOWN_MASK = STAGE_DOWN_W2 | STAGE_DOWN_W4;
constexpr uint64_t STAGE_ALL = STAGE_GATE_MASK | STAGE_DOWN_MASK;

#pragma pack(push, 8)
struct TilingDataHeader {
    uint64_t magic;
    uint64_t version;
    uint64_t expertCount;
    uint64_t m;
    uint64_t k;
    uint64_t n;
    uint64_t d;
    uint64_t totalBytes;
    uint64_t stageMask;
    uint64_t swigluVariant;
    uint64_t quantizedHiddenOffset;
    uint64_t quantizedHiddenBytes;
    uint64_t hiddenScaleOffset;
    uint64_t hiddenScaleBytes;
    uint64_t userWorkspaceBytes;
    uint64_t reserved;
};

// Register the entire serialized payload with OPC, including the component
// tiling blocks and their alignment gaps. Registering only the header would
// describe 128 bytes while the Host writes TILING_BYTES (1664 bytes).
struct TilingData {
    TilingDataHeader header;
    uint8_t gateW2Tiling[GATE_W2_TILING_BYTES];
    uint8_t gateW2Padding[GATE_W4_TILING_OFFSET - GATE_W2_TILING_OFFSET - GATE_W2_TILING_BYTES];
    uint8_t gateW4Tiling[GATE_W4_TILING_BYTES];
    uint8_t downW2Tiling[DOWN_W2_TILING_BYTES];
    uint8_t downW2Padding[DOWN_W4_TILING_OFFSET - DOWN_W2_TILING_OFFSET - DOWN_W2_TILING_BYTES];
    uint8_t downW4Tiling[DOWN_W4_TILING_BYTES];
};
#pragma pack(pop)

static_assert(sizeof(TilingDataHeader) == GATE_W2_TILING_OFFSET, "unexpected mixed tiling header layout");
static_assert(offsetof(TilingData, header) == 0, "unexpected mixed tiling header offset");
static_assert(offsetof(TilingData, gateW2Tiling) == GATE_W2_TILING_OFFSET, "unexpected Gate W2 tiling offset");
static_assert(offsetof(TilingData, gateW4Tiling) == GATE_W4_TILING_OFFSET, "unexpected Gate W4 tiling offset");
static_assert(offsetof(TilingData, downW2Tiling) == DOWN_W2_TILING_OFFSET, "unexpected Down W2 tiling offset");
static_assert(offsetof(TilingData, downW4Tiling) == DOWN_W4_TILING_OFFSET, "unexpected Down W4 tiling offset");
static_assert(sizeof(TilingData) == TILING_BYTES, "unexpected complete mixed tiling payload size");
static_assert(GATE_W2_TILING_OFFSET % TILING_ALIGNMENT == 0, "unaligned Gate W2 tiling");
static_assert(GATE_W4_TILING_OFFSET % TILING_ALIGNMENT == 0, "unaligned Gate W4 tiling");
static_assert(DOWN_W2_TILING_OFFSET % TILING_ALIGNMENT == 0, "unaligned Down W2 tiling");
static_assert(DOWN_W4_TILING_OFFSET % TILING_ALIGNMENT == 0, "unaligned Down W4 tiling");

} // namespace MixedW2W4GroupedMatmulSwigluQuantDownWeightNz

#endif
