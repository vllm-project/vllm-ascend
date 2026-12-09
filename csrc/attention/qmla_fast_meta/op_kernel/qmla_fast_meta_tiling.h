// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct QmlaFastMetaTilingData {
    uint32_t requests;
    uint32_t heads;
    uint32_t cores;
    uint32_t scheduleCols;
    uint32_t sections;
};
