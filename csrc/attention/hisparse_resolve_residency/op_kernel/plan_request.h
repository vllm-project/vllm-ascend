// SPDX-License-Identifier: Apache-2.0
// Request descriptor and page translation shared by the vector and SIMT stages
// of the A5 multi-core residency-planning path inside HisparseResolveResidency.
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace plan_team {
constexpr int kThreads = 512;
constexpr int kMaxTopK = 2048;
// Each refill row reserves eight words after the routes. A bit covers 32 positions.
constexpr int kRefillMaskWords = kMaxTopK / (32 * 32);
constexpr int kRefillTailWords = 8;
static_assert(kMaxTopK == 2048 && 4 * kRefillMaskWords == kRefillTailWords);
constexpr int kCutoffBit = 1 << 30;
constexpr int kDescendingKeyBase = 0x40000000;
constexpr int kDescriptorWords = 68;  // Parameter area, measured in 64-bit entries (32B-aligned storage offset).

enum class BlockMode : int { Fixed128 = 0, Pow2 = 1, General = 2 };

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
  Errors,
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
  MaxUnionRows,
  ResidentNullBlock,
  StateIndex,
  BlockSize,
  BlockShift,
  DivMul,
  DivShift,
  TopK,
  Counts,
  CountsStride
};

using Params = __ubuf__ uint64_t*;
using LocalWords = __ubuf__ int*;
using GlobalRows = __gm__ int*;

template <AscendC::HardEvent Event>
__aicore__ inline void fence(AscendC::TPipe& pipe) {
  auto id = pipe.AllocEventID<Event>();
  AscendC::SetFlag<Event>(id);
  AscendC::WaitFlag<Event>(id);
  pipe.ReleaseEventID<Event>(id);
}

__simt_callee__ inline int min_int(int a, int b) { return a < b ? a : b; }

// Compile-time block geometry dispatch:
// - Fixed128: exact >> 7 / << 7 / & 127 constants (zero overhead vs specialized 128 path).
// - Pow2:     runtime shifts/masks for any other power-of-2 block_size (1, 16, 32, 64, 256, ...).
// - General:  exact 32-bit unsigned magic-multiplier division for any non-pow2 block_size >= 3.
template <BlockMode Mode>
struct BlockGeom {
  int blockSize;
  int blockShift;
  int blockMask;
  uint32_t divMul;
  uint32_t divShift;

  __simt_callee__ inline static BlockGeom load(Params params) {
    BlockGeom g{};
    if constexpr (Mode == BlockMode::Fixed128) {
      g.blockSize = 128;
      g.blockShift = 7;
      g.blockMask = 127;
    } else if constexpr (Mode == BlockMode::Pow2) {
      g.blockSize = int(params[BlockSize]);
      g.blockShift = int(params[BlockShift]);
      g.blockMask = g.blockSize - 1;
    } else {
      g.blockSize = int(params[BlockSize]);
      g.divMul = uint32_t(params[DivMul]);
      g.divShift = uint32_t(params[DivShift]);
    }
    return g;
  }

  __simt_callee__ inline int size() const {
    if constexpr (Mode == BlockMode::Fixed128) {
      return 128;
    } else {
      return blockSize;
    }
  }

  __simt_callee__ inline unsigned div(unsigned x) const {
    if constexpr (Mode == BlockMode::Fixed128) {
      return x >> 7;
    } else if constexpr (Mode == BlockMode::Pow2) {
      return x >> blockShift;
    } else {
      return unsigned((uint64_t(x) * uint64_t(divMul)) >> divShift);
    }
  }

  __simt_callee__ inline int rem(int x, unsigned q) const {
    if constexpr (Mode == BlockMode::Fixed128) {
      return x & 127;
    } else if constexpr (Mode == BlockMode::Pow2) {
      return x & blockMask;
    } else {
      return x - int(q) * blockSize;
    }
  }

  __simt_callee__ inline int row_from_block(int block, int offset, int minPage) const {
    if (block < minPage) return -1;
    if constexpr (Mode == BlockMode::Fixed128) {
      return block <= 0xffffff ? (block << 7) + offset : -1;
    } else if constexpr (Mode == BlockMode::Pow2) {
      const int64_t row = (int64_t(block) << blockShift) + offset;
      return row <= 0x7fffffff ? int(row) : -1;
    } else {
      const int64_t row = int64_t(block) * int64_t(blockSize) + offset;
      return row <= 0x7fffffff ? int(row) : -1;
    }
  }

  __simt_callee__ inline bool live_tag(int tag, int block, int token, int remTok) const {
    if constexpr (Mode == BlockMode::Fixed128) {
      return tag >= 128 && (tag >> 7) == block && ((tag ^ token) & 127) == 0;
    } else if constexpr (Mode == BlockMode::Pow2) {
      return tag >= blockSize && (tag >> blockShift) == block && ((tag ^ token) & blockMask) == 0;
    } else {
      return tag >= blockSize && block >= 1 && int64_t(block) * int64_t(blockSize) + int64_t(remTok) == int64_t(tag);
    }
  }
};

template <BlockMode Mode>
__simt_callee__ inline int global_physical_row(const BlockGeom<Mode>& geom, GlobalRows pages, int cols, int token,
                                               int minPage = 1) {
  if (token < 0) return -1;
  const unsigned col = geom.div(unsigned(token));
  const int block = col < unsigned(cols) ? pages[col] : -1;
  return geom.row_from_block(block, geom.rem(token, col), minPage);
}

template <BlockMode Mode>
__simt_callee__ inline int local_physical_row(const BlockGeom<Mode>& geom, LocalWords pages, int token, int minimum) {
  if (token < 0) return -1;
  const unsigned col = geom.div(unsigned(token));
  const int block = pages[col];
  return geom.row_from_block(block, geom.rem(token, col), minimum);
}

template <BlockMode Mode>
__simt_callee__ inline int physical_row(const BlockGeom<Mode>& geom, LocalWords pages, GlobalRows backing, int columns,
                                        int token, int capacity) {
  if (token < 0) return -1;
  const unsigned col = geom.div(unsigned(token));
  if (col >= unsigned(columns)) return -1;
  const int block = columns <= capacity ? pages[col] : backing[col];
  return geom.row_from_block(block, geom.rem(token, col), 1);
}

template <BlockMode Mode>
__simt_callee__ inline int resident_physical_row(const BlockGeom<Mode>& geom, LocalWords pages, GlobalRows backing,
                                                 int columns, int token, int capacity, int64_t nullBlock,
                                                 bool& outOfBounds, int nHot) {
  if (token < 0) return -1;
  const unsigned col = geom.div(unsigned(token));
  if (col >= unsigned(columns)) return -1;
  const int block = columns <= capacity ? pages[col] : backing[col];
  if (block < 0 || int64_t(block) == nullBlock) return -1;
  const int row = geom.row_from_block(block, geom.rem(token, col), 0);
  if (row < 0 || unsigned(row) >= unsigned(nHot)) {
    outOfBounds = true;
    return -1;
  }
  return row;
}

__simt_callee__ inline int count_prior_bits(unsigned mask, int i) { return __popc(mask & ((1U << (i & 31)) - 1)); }

__simt_callee__ inline void clear_rows(Params params, int first, int end, bool clearErrors = true) {
  const int topk = int(params[TopK]);
  const int refillStride = topk + kRefillTailWords;
  const bool hasSwaps = params[SwapHost] != 0;
  const bool hasSwapCounts = params[SwapCounts] != 0;
  const bool hasValidCounts = params[Counts] != 0;
  const bool hasAttention = params[AttentionIndices] != 0;
  const bool hasErrors = clearErrors && params[Errors] != 0;
  for (int row = first; row < end; ++row) {
    if (hasSwapCounts && threadIdx.x == 0) ((GlobalRows)params[SwapCounts])[row] = 0;
    if (hasValidCounts && threadIdx.x == 0)
      ((GlobalRows)params[Counts])[int64_t(row) * int64_t(params[CountsStride])] = 0;
    if (hasErrors && threadIdx.x < 8) ((GlobalRows)params[Errors])[row * 8 + threadIdx.x] = 0;
    if (params[RefillPlan]) {
      GlobalRows plan = (GlobalRows)params[RefillPlan] + row * refillStride;
      if (threadIdx.x < kRefillTailWords) asc_stcg(plan + topk + threadIdx.x, int32_t{0});
      for (int col = threadIdx.x; col < topk; col += kThreads) asc_stcg(plan + col, int32_t{-1});
    }
    for (int col = threadIdx.x; col < topk; col += kThreads) {
      const int offset = row * topk + col;
      if (hasSwaps) {
        ((GlobalRows)params[SwapHost])[offset] = -1;
        ((GlobalRows)params[SwapDevice])[offset] = -1;
      }
      ((GlobalRows)params[PhysicalIndices])[offset] = -1;
      if (hasAttention) ((GlobalRows)params[AttentionIndices])[row * params[AttentionStride] + col] = -1;
    }
  }
}

}  // namespace plan_team
