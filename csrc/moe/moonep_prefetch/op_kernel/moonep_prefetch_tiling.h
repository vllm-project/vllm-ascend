// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

struct MoonepPrefetchTiling {
    int64_t experts;
    int64_t hidden;
    int64_t projection;
    int64_t slots;
    int64_t prefetch_qp;
};
