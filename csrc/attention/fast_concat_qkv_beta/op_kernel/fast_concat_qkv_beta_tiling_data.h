// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// This layout mirrors the host tiling data definition.
struct FastConcatQkvBetaTilingData {
    int32_t rows;
    int32_t qkvWidth;
    int32_t betaWidth;
};
