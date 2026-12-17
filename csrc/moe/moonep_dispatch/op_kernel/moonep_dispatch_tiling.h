// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ascend_moonep/kernels/types.h"

struct MoonepDispatchTiling {
    ascend_moonep::MoonEPDispatchTilingData config;
    uint64_t magic;
};
