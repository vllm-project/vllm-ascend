// SPDX-License-Identifier: Apache-2.0
// Request descriptor and page translation shared by the vector and SIMT stages.
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace {
constexpr int kThreads = 512;
constexpr int kTopK = 2048;
// Each refill row reserves eight words after the routes. A bit covers 32 positions.
constexpr int kRefillMaskWords = kTopK / (32 * 32);
constexpr int kRefillTailWords = 8;
constexpr int kRefillStride = kTopK + kRefillTailWords;
static_assert(kTopK == 2048 && 4 * kRefillMaskWords == kRefillTailWords);
constexpr int kCutoffBit = 1 << 30;
constexpr int kDescendingKeyBase = 0x40000000;
constexpr int kDescriptorWords = 64;  // Parameter area, measured in 64-bit entries.

enum Field {
  LogicalIndices,
  Starts,
  RequestStates,
  HostTable,
  ResidentTable,
  HotTable,
  ValidRows,
  Lengths,
  WriteSlots,
  RequestIds,
  HostRowTags,
  CachedTokens,
  Lru,
  PhysicalIndices,
  AttentionIndices,
  SwapHost,
  SwapDevice,
  SwapCounts,
  Stats,
  Rows,
  NumStates,
  SourceCols,
  ResidentCols,
  LogicalStride,
  SourceStride,
  ResidentStride,
  HotStride,
  AttentionStride,
  HostRows,
  HotRows,
  AttentionBlockStride,
  Requests,
  Slots64,
  HasWrites,
  FirstRow,
  RowLimit,
  RefillPlan,
  StateIndex
};

using Params = __ubuf__ uint64_t*;
using LocalWords = __ubuf__ int*;
using GlobalRows = __gm__ int*;

__simt_callee__ inline int min_int(int a, int b) { return a < b ? a : b; }

__simt_callee__ inline int global_physical_row(GlobalRows pages, int cols, int token, int minPage = 1) {
  const unsigned col = unsigned(token) >> 7;
  const int block = col < unsigned(cols) ? pages[col] : -1;
  return block >= minPage && block <= 0xffffff ? (block << 7) + (token & 127) : -1;
}

__simt_callee__ inline int local_physical_row(LocalWords pages, int token, int minimum) {
  if (token < 0) return -1;
  const int block = pages[token >> 7];
  return block >= minimum && block <= 0xffffff ? (block << 7) + (token & 127) : -1;
}

__simt_callee__ inline int physical_row(LocalWords pages, GlobalRows backing, int columns, int token, int capacity) {
  if (unsigned(token) >> 7 >= unsigned(columns)) return -1;
  if (columns <= capacity) return local_physical_row(pages, token, 1);
  return global_physical_row(backing, columns, token);
}

__simt_callee__ inline int count_prior_bits(unsigned mask, int i) { return __popc(mask & ((1U << (i & 31)) - 1)); }

__simt_callee__ inline void clear_rows(Params params, int first, int end) {
  for (int row = first; row < end; ++row) {
    if (threadIdx.x == 0) ((GlobalRows)params[SwapCounts])[row] = 0;
    if (params[RefillPlan]) {
      GlobalRows plan = (GlobalRows)params[RefillPlan] + row * kRefillStride;
      if (threadIdx.x < kRefillTailWords) asc_stcg(plan + kTopK + threadIdx.x, int32_t{0});
      for (int col = threadIdx.x; col < kTopK; col += kThreads) asc_stcg(plan + col, int32_t{-1});
    }
    for (int col = threadIdx.x; col < kTopK; col += kThreads) {
      const int offset = row * kTopK + col;
      ((GlobalRows)params[SwapHost])[offset] = -1;
      ((GlobalRows)params[SwapDevice])[offset] = -1;
      ((GlobalRows)params[PhysicalIndices])[offset] = -1;
      ((GlobalRows)params[AttentionIndices])[row * params[AttentionStride] + col] = -1;
    }
  }
}

}  // namespace
