// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/op_impl_registry.h"

#include <cstdint>
#include <limits>

inline bool ValidFastConcatShapes(const gert::Shape& qkv, const gert::Shape& beta) {
    if (qkv.GetDimNum() != 2 || beta.GetDimNum() != 2 || qkv.GetDim(0) != beta.GetDim(0)) {
        return false;
    }
    const int64_t q = qkv.GetDim(1);
    const int64_t b = beta.GetDim(1);
    return qkv.GetDim(0) >= 0 && qkv.GetDim(0) <= std::numeric_limits<int32_t>::max() &&
           q > 0 && q % 16 == 0 && b >= 12 && b % 2 == 0 && q <= 7680 && b <= 7680 - q;
}
