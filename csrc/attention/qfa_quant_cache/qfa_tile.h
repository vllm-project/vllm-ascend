// SPDX-License-Identifier: Apache-2.0
#pragma once

// Both the local cache writer and the PCP packet writer use TND Q and NT descales.
// A tile contains consecutive tokens from a single Q head, or a contiguous K/V slice.
namespace qfa {
struct Tile {
  uint32_t start;
  uint32_t rows;
  uint32_t qRow;
  uint32_t scaleIndex;
};

__aicore__ inline Tile tile_for(uint32_t task, uint32_t nq, uint32_t nk, uint32_t tokens,
                               uint32_t heads, uint32_t queryRows, uint32_t kvRows) {
  const bool query = task < nq;
  const uint32_t index = query ? task / heads : (task - nq < nk ? task - nq : task - nq - nk);
  const uint32_t head = query ? task - index * heads : 0;
  const uint32_t height = query ? queryRows : kvRows;
  const uint32_t start = index * height;
  const uint32_t rows = tokens - start < height ? tokens - start : height;
  return {start, rows, start * heads + head, head * tokens + start};
}
}  // namespace qfa
