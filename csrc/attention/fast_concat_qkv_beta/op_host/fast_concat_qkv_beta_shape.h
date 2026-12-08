// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/op_impl_registry.h"

#include <cstdint>
#include <limits>

inline int64_t GetFastConcatBetaWidth(const gert::Shape& qkv, const gert::Shape& beta) {
    if (qkv.GetDimNum() != 2) {
        return 0;
    }
    const int64_t rows = qkv.GetDim(0);
    const int64_t q = qkv.GetDim(1);
    if (rows < 0 || rows > std::numeric_limits<int32_t>::max() || q <= 0 || q % 16 != 0 || q > 7680) {
        return 0;
    }
    int64_t b = 0;
    if (beta.GetDimNum() == 2 && beta.GetDim(0) == rows) {
        b = beta.GetDim(1);
    } else if (beta.GetDimNum() == 1 && rows > 0) {
        b = beta.GetDim(0) - (rows - 1) * 16;
        if (b != 6 && b != 12) {
            return 0;
        }
    }
    return (b == 6 || b >= 12) && b % 2 == 0 && b <= 7680 - q ? b : 0;
}
