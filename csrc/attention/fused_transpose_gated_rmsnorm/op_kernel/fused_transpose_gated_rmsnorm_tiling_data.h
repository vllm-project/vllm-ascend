// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct FusedTransposeGatedRmsnormTilingData {
    int32_t tpSize;
    int32_t capacity;
    int32_t tokens;
    int32_t rankHeads;
    int32_t chunksPerRank;
    int32_t tokensPerChunk;
    int32_t gateStride;
    float eps;
};
