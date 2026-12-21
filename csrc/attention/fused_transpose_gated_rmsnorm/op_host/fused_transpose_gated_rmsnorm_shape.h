// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/op_impl_registry.h"
#include <cstdint>
#include <limits>

namespace optiling {
struct KdaNormDimensions {
    int64_t tokens;
    int64_t tpSize;
    int64_t capacity;
    int64_t rankHeads;
    int64_t gateStride;
};

inline bool readKdaNormDimensions(const gert::RuntimeAttrs* attrs, KdaNormDimensions& p) {
    if (attrs == nullptr) {
        return false;
    }
    for (size_t index = 0; index < 5; ++index) {
        if (attrs->GetInt(index) == nullptr) {
            return false;
        }
    }
    p = {*attrs->GetInt(0), *attrs->GetInt(1), *attrs->GetInt(2), *attrs->GetInt(3), *attrs->GetInt(4)};
    if (p.tokens < 0 || p.tpSize <= 0 || p.capacity < p.tokens ||
        p.capacity > std::numeric_limits<int32_t>::max() || p.rankHeads <= 0 || p.rankHeads > 12) {
        return false;
    }
    const int64_t width = p.rankHeads * 128;
    return p.tpSize - 1 <= std::numeric_limits<uint16_t>::max() / (width / 16) &&
           p.gateStride >= width && p.gateStride <= std::numeric_limits<int32_t>::max() / 2 &&
           (p.tpSize == 1 || p.gateStride == width);
}
}  // namespace optiling
