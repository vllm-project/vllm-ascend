// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ascend_moonep/kernels/types.h"

struct MoonepCombineWeightedTiling {
    ascend_moonep::MoonEPCombineTilingData config;
};

struct MoonepCombineUdmaWeightedTiling {
    ascend_moonep::MoonEPUdmaCombineTilingData config;
    uint64_t invocation_magic;
};
