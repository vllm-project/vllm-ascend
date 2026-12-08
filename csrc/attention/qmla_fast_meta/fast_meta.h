// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" void launch_qmla_fast_meta(
    void* stream,
    uint8_t* lengths,
    uint8_t* cu,
    uint8_t* used,
    uint8_t* schedule,
    uint32_t requests,
    uint32_t heads,
    uint32_t cores,
    uint32_t schedCols,
    uint32_t sections);
