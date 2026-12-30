// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// This layout mirrors the host tiling data definition.
struct MegaPostSfaGateTilingData {
    uint32_t tLocal;
    uint32_t tpSize;
    uint32_t chunkSize;
    uint32_t gateCap;
    uint32_t oCap;
};
