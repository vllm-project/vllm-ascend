// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ascend_moonep/kernels/types.h"

struct MoonepPlanningTiling {
    ascend_moonep::PlanningTilingData config;
    uint64_t extra;
};
