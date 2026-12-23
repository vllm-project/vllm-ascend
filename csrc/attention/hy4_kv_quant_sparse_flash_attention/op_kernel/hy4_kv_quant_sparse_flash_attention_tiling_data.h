// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct Hy4QsfaTilingData {
    int32_t batch;
    int32_t queryRows;
    int32_t kvRows;
    float scale;
    int32_t rowBytes;
    int32_t queryHeads;
};
