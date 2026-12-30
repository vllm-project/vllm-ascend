// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/op_impl_registry.h"

#include <cstdint>
#include <limits>

struct MegaPostGateDimensions {
    int64_t tLocal;
    int64_t tpSize;
    int64_t chunkSize;
    int64_t gateCap;
    int64_t oCap;
};

inline bool ReadMegaPostGateDimensions(const gert::RuntimeAttrs* attrs, MegaPostGateDimensions& dims) {
    if (attrs == nullptr) {
        return false;
    }
    const auto* tokens = attrs->GetInt(0);
    const auto* ranks = attrs->GetInt(1);
    const auto* width = attrs->GetInt(2);
    const auto* gateCap = attrs->GetInt(3);
    const auto* outputCap = attrs->GetInt(4);
    if (tokens == nullptr || ranks == nullptr || width == nullptr || gateCap == nullptr || outputCap == nullptr) {
        return false;
    }
    dims = {*tokens, *ranks, *width, *gateCap, *outputCap};
    constexpr int64_t kMax = std::numeric_limits<uint32_t>::max();
    constexpr int64_t kTile = 2048;
    if (*tokens < 0 || *ranks <= 0 || *ranks > kMax || *width <= 0 || *width > kMax - (kTile - 1) ||
        *gateCap < *tokens || *gateCap > kMax || *outputCap < *tokens) {
        return false;
    }
    const int64_t tiles = (*width + kTile - 1) / kTile;
    return *outputCap <= kMax / tiles / *ranks;
}
