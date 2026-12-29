// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#pragma once

#include <cstdint>

constexpr uint32_t WIDTH = 512;
constexpr uint32_t MAX_PAGES = 8;
constexpr uint32_t MAX_ROWS = 8;  // Rows in one vector tile.
constexpr uint32_t MAX_N = MAX_ROWS * WIDTH;

// Direct launches consume the host pointer list here. A short span runs
// alone. The separate Long table entry point reads device addresses on-chip.
struct PageBatch {
  uint8_t* pages[MAX_PAGES];
  uint32_t rows;
  uint32_t blocks;
  uint32_t tileRows;

  bool Prepare(uint8_t* const* inputs, uint8_t* output, uint32_t count, uint32_t pageRows, uint32_t packedWidth,
               uint32_t capacity) {
    if (!inputs || !output || !count || count > MAX_PAGES || !pageRows || pageRows > 128) return false;
    if (count > 1 && pageRows != 64 && pageRows != 128) return false;
    rows = count * pageRows;
    tileRows = count == 1 ? 4 : MAX_ROWS;
    const uint32_t tiles = (rows + tileRows - 1) / tileRows;
    blocks = tiles < 24 ? tiles : 24;
    const uintptr_t dest = reinterpret_cast<uintptr_t>(output);
    const uintptr_t bytes = rows * packedWidth;
    if ((dest & 31) || dest + bytes < dest || bytes > capacity) return false;
    for (uint32_t i = 0; i < MAX_PAGES; ++i) {
      pages[i] = inputs[i < count ? i : 0];
      const uintptr_t src = reinterpret_cast<uintptr_t>(pages[i]);
      const uintptr_t end = src + pageRows * WIDTH * sizeof(uint16_t);
      if (!src || (src & 31) || end < src || (src < dest + bytes && dest < end)) return false;
    }
    return true;
  }
};
