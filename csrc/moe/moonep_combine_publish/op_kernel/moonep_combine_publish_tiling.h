// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct MoonepCombinePublishTiling {
    uint32_t source_rows;
    uint32_t destination_rows;
    uint32_t hidden;
    uint32_t groups;
    uint32_t blocks;
    uint32_t use_counts;
    uint32_t clear_tail;
};
