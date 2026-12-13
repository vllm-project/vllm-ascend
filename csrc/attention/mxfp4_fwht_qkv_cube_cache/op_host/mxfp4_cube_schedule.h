// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "../op_kernel/mxfp4_fwht_qkv_cube_cache_tiling_data.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace vllm_ascend::mxfp4 {

struct CubeSchedule {
  uint32_t tile_rows;
  uint32_t q_blocks;
  uint32_t k_blocks;
  uint32_t v_blocks;
};

// The kernel rotates a whole tile even for a partial tail. Charge the rotation
// and the per-tile handoff separately from work proportional to live rows.
constexpr uint64_t cube_lane_cost(uint32_t rows, uint32_t tile_rows, uint32_t tiles, uint32_t blocks,
                                  uint32_t row_cost) {
  constexpr uint32_t cube_row_cost = 2;
  constexpr uint32_t tile_handoff_cost = 96;
  constexpr uint32_t pipeline_fill_row_cost = 12;
  const uint32_t waves = 1 + (tiles - 1) / blocks;
  // RunGroup gives the last core the tail and one of the longest partitions.
  const uint32_t tail = (rows - 1) % tile_rows + 1;
  const uint64_t full_rows = static_cast<uint64_t>(waves) * tile_rows;
  const auto longest_rows = (tiles % blocks == 1 || blocks == 1) ? full_rows - tile_rows + tail : full_rows;
  // The first tile pays an unhidden Cube-to-Vector pipeline fill.
  return static_cast<uint64_t>(waves) * (tile_handoff_cost + tile_rows * cube_row_cost) + longest_rows * row_cost +
         tile_rows * pipeline_fill_row_cost;
}

struct CubeScheduleCandidate {
  CubeSchedule schedule;
  uint64_t critical;
  uint64_t sum;
};

constexpr CubeScheduleCandidate cube_schedule_for_tile(std::array<uint32_t, 3> rows, uint32_t cores, uint32_t tile_rows,
                                                       std::array<uint32_t, 3> row_cost) {
  std::array<uint32_t, 3> blocks{1, 1, 1};
  std::array<uint32_t, 3> tiles{};
  std::array<uint64_t, 3> cost{};
  for (size_t lane = 0; lane < rows.size(); ++lane) {
    tiles[lane] = 1 + (rows[lane] - 1) / tile_rows;
    cost[lane] = cube_lane_cost(rows[lane], tile_rows, tiles[lane], blocks[lane], row_cost[lane]);
  }
  for (uint32_t used = blocks.size(); used < cores; ++used) {
    size_t lane = rows.size();
    for (size_t candidate = 0; candidate < rows.size(); ++candidate) {
      if (blocks[candidate] < tiles[candidate] && (lane == rows.size() || cost[candidate] > cost[lane])) {
        lane = candidate;
      }
    }
    if (lane == rows.size()) {
      break;
    }
    ++blocks[lane];
    cost[lane] = cube_lane_cost(rows[lane], tile_rows, tiles[lane], blocks[lane], row_cost[lane]);
  }
  return {{tile_rows, blocks[0], blocks[1], blocks[2]},
          *std::max_element(cost.begin(), cost.end()),
          cost[0] + cost[1] + cost[2]};
}

// One mixed block uses one AIC and two AIVs. Each lane gets at least one
// block and never more than it has tiles. Unused capacity can go to any lane.
constexpr uint32_t kLongPrefillKvRows = 8192;
constexpr uint32_t kMediumPrefillKvRows = 8 * SMALL_TILE_ROWS;
constexpr uint32_t kHighQueryGroupSize = 8;

constexpr CubeSchedule cube_schedule(uint32_t q_rows, uint32_t kv_rows, uint32_t cores) {
  constexpr std::array<uint32_t, 3> tile_sizes{TINY_TILE_ROWS, SMALL_TILE_ROWS, MEDIUM_TILE_ROWS};
  constexpr uint32_t q_cost = 3;
  constexpr uint32_t kv_cost = 3;
  constexpr uint32_t k_cache_row_cost = 4;
  constexpr uint32_t v_cache_row_cost = 1;
  const std::array<uint32_t, 3> rows{q_rows, kv_rows, kv_rows};
  const std::array<uint32_t, 3> row_cost{q_cost, kv_cost + k_cache_row_cost, kv_cost + v_cache_row_cost};
  const uint32_t tiny_q_tiles = 1 + (q_rows - 1) / TINY_TILE_ROWS;
  const uint32_t tiny_kv_tiles = 1 + (kv_rows - 1) / TINY_TILE_ROWS;
  CubeScheduleCandidate best{{}, std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max()};
  for (const auto tile_rows : tile_sizes) {
    // The 32-row kernel assigns exactly one tile to each mixed block.
    if (tile_rows == TINY_TILE_ROWS && tiny_q_tiles + 2 * tiny_kv_tiles > cores) {
      continue;
    }
    const auto candidate = cube_schedule_for_tile(rows, cores, tile_rows, row_cost);
    if (candidate.critical < best.critical || (candidate.critical == best.critical && candidate.sum < best.sum)) {
      best = candidate;
    }
  }
  // On long GQA prefill, a K tile's extra cache writes are overlapped with
  // the Cube rotation of the next tile. Prefer another Q block when that
  // lowers the longest partition and leaves enough K blocks for cache writes.
  const bool high_query_ratio = q_rows / kv_rows >= kHighQueryGroupSize;
  if (high_query_ratio && kv_rows >= kLongPrefillKvRows) {
    constexpr uint32_t prefill_k_cache_cost = 3;
    constexpr std::array<uint32_t, 3> prefill_row_cost{q_cost, kv_cost + prefill_k_cache_cost, kv_cost + v_cache_row_cost};
    auto schedule = best.schedule;
    const auto tuned = cube_schedule_for_tile(rows, cores, schedule.tile_rows, prefill_row_cost).schedule;
    if (tuned.k_blocks < schedule.k_blocks) {
      const uint32_t q_tiles = 1 + (q_rows - 1) / schedule.tile_rows;
      const uint32_t moved = std::min(schedule.k_blocks - tuned.k_blocks, q_tiles - schedule.q_blocks);
      schedule.q_blocks += moved;
      schedule.k_blocks -= moved;
    }
    return schedule;
  }
  if (high_query_ratio && kv_rows >= kMediumPrefillKvRows && best.schedule.tile_rows == SMALL_TILE_ROWS) {
    constexpr std::array<uint32_t, 3> prefill_row_cost{q_cost, kv_cost + 1, kv_cost + v_cache_row_cost};
    return cube_schedule_for_tile(rows, cores, best.schedule.tile_rows, prefill_row_cost).schedule;
  }
  return best.schedule;
}
}  // namespace vllm_ascend::mxfp4
