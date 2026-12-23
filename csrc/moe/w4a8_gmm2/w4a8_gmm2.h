// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include <cstdint>

namespace vllm_ascend::w4a8 {
constexpr uint32_t MAX_ROWS = 32;
constexpr uint32_t MAX_EXPERTS = 256;
constexpr uint32_t MAX_N = 4096;
constexpr uint32_t TILE_N = 256;
// One word per task (at most one per row), two counters and 32-byte alignment.
constexpr uint32_t ROW_MAP = ((MAX_ROWS + 2 + 7) / 8) * 8;
constexpr uint32_t TABLE_WORDS = ROW_MAP + MAX_ROWS;

void LaunchCube(void* stream, uint8_t* table, uint8_t* packed, uint8_t* weight, uint8_t* scale, uint8_t* partial,
                uint32_t k, uint32_t n, uint32_t cubeCores);

void Launch(void* stream, uint8_t* x, uint8_t* weight, uint8_t* scale, uint8_t* bias, uint8_t* perToken,
            uint8_t* counts, uint8_t* table, uint8_t* packed, uint8_t* partial, uint8_t* output, uint32_t rows,
            uint32_t experts, uint32_t k, uint32_t n, uint32_t cubeCores);
}  // namespace vllm_ascend::w4a8
