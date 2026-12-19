// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#ifndef VLLM_ASCEND_MOE_GATING_TOP_K_HASH_A3_EPLB_H
#define VLLM_ASCEND_MOE_GATING_TOP_K_HASH_A3_EPLB_H

#include "common.h"

namespace MoeGatingTopKHash::A3Eplb {
using namespace AscendC;

// Absolute byte offsets in the AIV unified buffer. The two tile types
// own this memory for the whole call and do not allocate a TPipe.
template <typename T = float>
__aicore__ inline __ubuf__ T* ub(uint32_t offset) {
  return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(offset));
}

// A3 EPLB uses two inputs per row: logits and a row of the circular
// logical-to-physical table. The FP32 path carries opaque uint32 payloads
// through the sort. Logical lane order decides ties even when physical IDs
// are non-monotone, repeated, or larger than the FP32 exact-integer range.
// The grouped path reuses the activation and normalization primitives.
template <int EXPERTS, int TOP_K, int ROWS>
class Tile {
 protected:
  static_assert(EXPERTS == 32 || EXPERTS == 64 || EXPERTS == 128 || EXPERTS == 256 || EXPERTS == 512);
  static_assert(TOP_K == (EXPERTS == 512 ? 10 : 8));
  static_assert(ROWS == 1 || ROWS == 4 || ROWS == 8);
  // One repeat is eight 32-byte blocks. FP32 uses 64 lanes per repeat.
  static constexpr int LANES = REPEAT_BYTES / sizeof(float);
  static constexpr int BLOCK_FLOATS = BLOCK_BYTES / sizeof(float);
  static constexpr int CHUNKS = (EXPERTS + LANES - 1) / LANES;
  static constexpr int ROW_BLOCKS = EXPERTS / BLOCK_FLOATS;
  static constexpr int REPEATS = (ROWS * EXPERTS + LANES - 1) / LANES;
  static constexpr int RESULT_BLOCKS = (TOP_K + BLOCK_FLOATS - 1) / BLOCK_FLOATS;
  // Top-10 uses two blocks per row in UB but writes exactly ten elements.
  static constexpr int PITCH = RESULT_BLOCKS * BLOCK_FLOATS;
  static constexpr uint64_t ROW_MASK = EXPERTS < LANES ? 0xffffffffULL : ~0ULL;
  static constexpr uint64_t TILE_MASK = ROWS * EXPERTS < LANES ? 0xffffffffULL : ~0ULL;

  // Byte offsets in three 64 KiB UB regions. The first two each hold two
  // dense tiles and one tile of interleaved pairs. A reduction produces at
  // most eight FP32 scalars, i.e. one 32-byte block, per chunk.
  // The last region holds reductions, packed outputs and sigmoid ones.
  static constexpr int REGION_BYTES = 64 * 1024;
  static constexpr int TILE_BYTES = ROWS * EXPERTS * sizeof(float);
  enum Offset : uint32_t {
    INPUT_OFFSET = 0,
    ROUTES_OFFSET = TILE_BYTES,
    SCRATCH_OFFSET = 2 * TILE_BYTES,
    SCORES_OFFSET = REGION_BYTES,
    WORK_OFFSET = REGION_BYTES + TILE_BYTES,
    PAIRS_OFFSET = REGION_BYTES + 2 * TILE_BYTES,
    STATS_OFFSET = 2 * REGION_BYTES,
    PARTIALS_OFFSET = STATS_OFFSET + BLOCK_BYTES,
    SPLAT_OFFSET = PARTIALS_OFFSET + REPEAT_BYTES,
    VALUES_OFFSET = SPLAT_OFFSET + REPEAT_BYTES,
    WEIGHTS_OFFSET = VALUES_OFFSET + ROWS * PITCH * sizeof(float),
    INDICES_OFFSET = WEIGHTS_OFFSET + ROWS * PITCH * sizeof(float),
    COMPACT_IDS_OFFSET = INDICES_OFFSET + ROWS * PITCH * sizeof(int32_t),
    ONES_OFFSET = COMPACT_IDS_OFFSET + (TOP_K == 10 && ROWS > 1 ? ROWS * PITCH * sizeof(int32_t) : 0)
  };
  static_assert(4 * TILE_BYTES <= REGION_BYTES && ONES_OFFSET + TILE_BYTES <= 3 * REGION_BYTES);

  __aicore__ static inline void broadcast_stats() {
    // One block per row. Arithmetic reuses that block with a zero block stride.
    set_vector_mask(0, ~0ULL);
    vbrcb(ub<uint32_t>(SPLAT_OFFSET), ub<uint32_t>(STATS_OFFSET), 1, 8, 1);
    pipe_barrier(PIPE_V);
  }

  __aicore__ static inline void apply_sigmoid() {
    auto x = ub(INPUT_OFFSET);
    auto tmp = ub(WORK_OFFSET);
    auto scores = ub(SCORES_OFFSET);
    auto ones = ub(ONES_OFFSET);
    set_vector_mask(0, TILE_MASK);
    vmuls(tmp, x, -1.0f, REPEATS, 1, 1, 8, 8);
    vector_dup(ones, 1.0f, REPEATS, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(scores, tmp, REPEATS, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(tmp, scores, 1.0f, REPEATS, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(scores, ones, tmp, REPEATS, 1, 1, 1, 8, 8, 8);
  }

  template <bool SCALAR_RECIPROCAL = false>
  __aicore__ static inline void apply_softmax() {
    auto x = ub(INPUT_OFFSET);
    auto tmp = ub(WORK_OFFSET);
    auto scores = ub(SCORES_OFFSET);
    auto stat = ub(STATS_OFFSET);
    auto partial = ub(PARTIALS_OFFSET);
    auto broadcast = ub(SPLAT_OFFSET);
    set_vector_mask(0, ROW_MASK);
    if constexpr (CHUNKS == 1) {
      vcmax(stat, x, ROWS, 1, 1, ROW_BLOCKS, Order_t::ONLY_VALUE);
    } else {
      // Interleave partials so each row's maxima occupy exactly one block.
      constexpr int SPACING = BLOCK_FLOATS / CHUNKS;
      vcmax(partial, x, ROWS * CHUNKS, SPACING, 1, 8, Order_t::ONLY_VALUE);
      pipe_barrier(PIPE_V);
      // Pick the first lane of each equally spaced partial in its block.
      constexpr uint64_t PARTIAL_MASK = ((1ULL << BLOCK_FLOATS) - 1) / ((1ULL << SPACING) - 1);
      set_vector_mask(0, PARTIAL_MASK);
      vcmax(stat, partial, ROWS, 1, 1, 1, Order_t::ONLY_VALUE);
    }
    pipe_barrier(PIPE_V);
    broadcast_stats();
    set_vector_mask(0, ROW_MASK);
#pragma clang loop unroll_count(2)
    for (int j = 0; j < CHUNKS; ++j) {
      vsub(scores + j * LANES, x + j * LANES, broadcast, ROWS, 1, 1, 0, ROW_BLOCKS, ROW_BLOCKS, 1);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0, TILE_MASK);
    vexp(tmp, scores, REPEATS, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    // Reproduce ReduceSum's FP32 issue order across 64-lane partials.
    // A tree can change which expert wins at the final rounded cutoff.
    set_vector_mask(0, ROW_MASK);
    vcadd(stat, tmp, ROWS, 1, 1, ROW_BLOCKS, 0);
    // Limit live UB addresses in the E=512 vector loops.
#pragma clang loop unroll_count(2)
    for (int j = 1; j < CHUNKS; ++j) {
      vcadd(partial + j * BLOCK_FLOATS, tmp + j * LANES, ROWS, 1, 1, ROW_BLOCKS, 0);
    }
    set_vector_mask(0, (1ULL << ROWS) - 1);
    for (int j = 1; j < CHUNKS; ++j) {
      pipe_barrier(PIPE_V);
      vadd(stat, stat, partial + j * BLOCK_FLOATS, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (SCALAR_RECIPROCAL) {
      // The grouped path divides in the scalar pipeline. VDIV can round
      // differently before the result is narrowed to BF16.
      set_flag(PIPE_V, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
      set_vector_mask(0, ROW_MASK);
      for (int i = 0; i < ROWS; ++i) {
        float reciprocal = 1.0f / stat[i];
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        vmuls(scores + i * EXPERTS, tmp + i * EXPERTS, static_cast<float>(reciprocal), CHUNKS, 1, 1, 8, 8);
      }
      return;
    }
    broadcast_stats();
    set_vector_mask(0, ROW_MASK);
#pragma clang loop unroll_count(2)
    for (int j = 0; j < CHUNKS; ++j) {
      vdiv(scores + j * LANES, tmp + j * LANES, broadcast, ROWS, 1, 1, 0, ROW_BLOCKS, ROW_BLOCKS, 1);
    }
  }

  template <int LISTS, int LENGTH, int COUNT, int KEEP = LENGTH>
  __aicore__ static inline void merge_runs(__ubuf__ float* dst, __ubuf__ float* src) {
    // Each run contains interleaved FP32 values and 32-bit payloads.
    static_assert(LISTS == 2 || LISTS == 4);
    // A lower-ranked pair already has K predecessors in its own run.
    // Keep an aligned prefix, in logical order, for the last merge only.
    static_assert(KEEP >= TOP_K && KEEP <= LENGTH && KEEP % BLOCK_FLOATS == 0);
    constexpr int STRIDE = LENGTH * 2;
    // The merge descriptor packs one length per 16 bits. Bits 8..11 of
    // the control word enable input lists. Bits 0..7 carry the repeat count.
    // Repeated merges advance by the full lengths, so issue partial ones
    // explicitly at each row's actual stride.
    constexpr uint64_t LENGTHS = (LISTS == 2 ? 0x00010001ULL : 0x0001000100010001ULL) * KEEP;
    constexpr int MERGES_PER_CALL = LISTS == 4 && KEEP == LENGTH ? COUNT : 1;
    constexpr uint64_t CONTROL = MERGES_PER_CALL | (((1ULL << LISTS) - 1) << 8);
    for (int i = 0; i < COUNT; i += MERGES_PER_CALL) {
      auto input = src + i * LISTS * STRIDE;
      __ubuf__ float* inputs[4] = {input, input + STRIDE, LISTS == 4 ? input + 2 * STRIDE : input,
                                   LISTS == 4 ? input + 3 * STRIDE : input};
      vmrgsort4(dst + i * LISTS * STRIDE, inputs, LENGTHS, CONTROL);
    }
  }

  __aicore__ static inline void sort_scores() {
    // Only merge adjacent runs belonging to the same token.
    auto scratch = ub(SCRATCH_OFFSET);
    auto pairs = ub(PAIRS_OFFSET);
    auto scores = ub(SCORES_OFFSET);
    auto ids = ub<uint32_t>(ROUTES_OFFSET);
    constexpr int RUNS = EXPERTS / ONE_REPEAT_SORT_NUM;
    if constexpr (RUNS == 1) {
      vbitsort(pairs, scores, ids, ROWS);
    } else if constexpr (RUNS <= 4) {
      vbitsort(scratch, scores, ids, ROWS * RUNS);
      pipe_barrier(PIPE_V);
      merge_runs<RUNS, ONE_REPEAT_SORT_NUM, ROWS>(pairs, scratch);
    } else {
      vbitsort(pairs, scores, ids, ROWS * RUNS);
      pipe_barrier(PIPE_V);
      merge_runs<4, ONE_REPEAT_SORT_NUM, ROWS * RUNS / 4>(scratch, pairs);
      pipe_barrier(PIPE_V);
      merge_runs<RUNS / 4, 4 * ONE_REPEAT_SORT_NUM, ROWS, PITCH>(pairs, scratch);
    }
  }

  __aicore__ static inline void unpack_and_normalize() {
    // Patterns 1 and 2 select alternating words. No data mask is read.
    auto unused = ub<uint32_t>(INPUT_OFFSET);
    set_mask_count();
    set_vector_mask(0, 2 * TOP_K);
    for (int i = 0; i < ROWS; ++i) {
      auto sorted = ub<uint32_t>(PAIRS_OFFSET) + i * EXPERTS * 2;
      vreducev2(ub<uint32_t>(VALUES_OFFSET) + i * PITCH, sorted, unused, 1, 1, 1, 8, 0);
      vreducev2(ub<uint32_t>(INDICES_OFFSET) + i * PITCH, sorted, unused, 1, 1, 2, 8, 0);
    }
    set_mask_norm();
    pipe_barrier(PIPE_V);
    normalize_values();
  }

  __aicore__ static inline void normalize_values() {
    auto values = ub(VALUES_OFFSET);
    auto sum = ub(STATS_OFFSET);
    set_vector_mask(0, (1ULL << TOP_K) - 1);
    vcadd(sum, values, ROWS, 1, 1, RESULT_BLOCKS, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, (1ULL << ROWS) - 1);
    // The host dispatch admits only the default epsilon.
    constexpr float EPSILON = 1e-20f;
    vadds(sum, sum, static_cast<float>(EPSILON), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    broadcast_stats();
    set_vector_mask(0, (1ULL << TOP_K) - 1);
    vdiv(ub(WEIGHTS_OFFSET), values, ub(SPLAT_OFFSET), ROWS, 1, 1, 0, RESULT_BLOCKS, RESULT_BLOCKS, 1);
  }

  __aicore__ static inline void load_routes(GM_ADDR table, int64_t row, int64_t period) {
    // Each core reads its first phase on every launch. The UB contents
    // are reusable exactly when a whole wave advances by full periods.
    const int64_t step = GetBlockNum() * ROWS;
    if (row < step || step % period != 0) {
      // Issue one contiguous read per span of the circular table. Most
      // tiles need just one read.
      auto routes = ub<uint32_t>(ROUTES_OFFSET);
      auto src = reinterpret_cast<__gm__ uint32_t*>(table);
      // Only full FP32 repeats pay for the extra synchronization.
      if constexpr (ROWS > 1 && EXPERTS >= LANES) {
        if (period == 1) {
          // A single phase is shared by all rows. Fetch it once per core
          // and broadcast the integer payloads across the tile in UB.
          copy_gm_to_ubuf(routes, src, 0, 1, ROW_BLOCKS, 0, 0);
          set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
          auto offsets = ub<int32_t>(ROUTES_OFFSET);
          set_vector_mask(0, ROW_MASK);
          for (int j = 0; j < CHUNKS; ++j) {
            vadds(offsets + EXPERTS + j * LANES, offsets + j * LANES, 0, ROWS - 1, 1, 1, ROW_BLOCKS, 0);
          }
          return;
        }
      }
      int64_t start = row % period;
      int done = 0;
      do {
        const int left = ROWS - done;
        const int count = period - start < left ? static_cast<int>(period - start) : left;
        copy_gm_to_ubuf(routes + done * EXPERTS, src + start * EXPERTS, 0, 1, count * ROW_BLOCKS, 0, 0);
        done += count;
        start = 0;
      } while (ROWS > 1 && done < ROWS);
    }
  }

 public:
  // Keep the vector instructions out of the outer loop. Inlining hoists
  // UB addresses into live scalar registers and spills the GM pointers.
  __aicore__ static __attribute__((noinline)) void process_tile(GM_ADDR x, GM_ADDR table, GM_ADDR y, GM_ADDR ids,
                                                                int64_t row, int64_t period, bool sigmoid, int valid) {
    // A partial tile runs the same row-independent vector instructions.
    // Initialize the inactive rows in UB and never access them in GM.
    if constexpr (ROWS > 1) {
      if (valid < ROWS) {
        set_vector_mask(0, TILE_MASK);
        vector_dup(ub(INPUT_OFFSET), 0.0f, REPEATS, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf(ub(INPUT_OFFSET), reinterpret_cast<__gm__ float*>(x) + row * EXPERTS, 0, 1, valid * ROW_BLOCKS, 0,
                    0);
    load_routes(table, row, period);
    set_vector_mask(0, 0xff);
    vector_dup(ub(STATS_OFFSET), 0.0f, 1, 1, 1, 8, 8);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (sigmoid) {
      apply_sigmoid();
    } else {
      apply_softmax();
    }
    pipe_barrier(PIPE_V);
    sort_scores();
    // The next load can overlap normalization of the current tile. Only
    // the result buffers must wait for the preceding store to retire.
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    unpack_and_normalize();
    if constexpr (TOP_K == 10 && ROWS > 1) {
      // Ten live words in each sixteen-word UB row. Compact four rows
      // per repeat, reusing the unpacked values buffer after normalization.
      auto mask = ub<int32_t>(SCRATCH_OFFSET);
      constexpr int32_t TEN_OF_SIXTEEN = 0x03ff03ff;
      constexpr int REPEATS_TO_STORE = ROWS * PITCH / LANES;
      set_vector_mask(0, 0x3);
      vector_dup(mask, static_cast<int32_t>(TEN_OF_SIXTEEN), 1, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      set_vector_mask(0, ~0ULL);
      vreducev2(ub<uint32_t>(VALUES_OFFSET), ub<uint32_t>(WEIGHTS_OFFSET), ub<uint32_t>(SCRATCH_OFFSET),
                REPEATS_TO_STORE, 1, 0, 8, 0);
      vreducev2(ub<uint32_t>(COMPACT_IDS_OFFSET), ub<uint32_t>(INDICES_OFFSET), ub<uint32_t>(SCRATCH_OFFSET),
                REPEATS_TO_STORE, 1, 0, 8, 0);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto dst = reinterpret_cast<__gm__ float*>(y) + row * TOP_K;
    auto idx = reinterpret_cast<__gm__ int32_t*>(ids) + row * TOP_K;
    if constexpr (TOP_K == BLOCK_FLOATS) {
      copy_ubuf_to_gm(dst, ub(WEIGHTS_OFFSET), 0, 1, valid, 0, 0);
      copy_ubuf_to_gm(idx, ub<int32_t>(INDICES_OFFSET), 0, 1, valid, 0, 0);
    } else if constexpr (ROWS > 1) {
      copy_ubuf_to_gm_align_b32(dst, ub(VALUES_OFFSET), 0, 1, valid * TOP_K * sizeof(float), 0, 0, 0, 0);
      copy_ubuf_to_gm_align_b32(idx, ub<int32_t>(COMPACT_IDS_OFFSET), 0, 1, valid * TOP_K * sizeof(int32_t), 0, 0, 0,
                                0);
    } else {
      copy_ubuf_to_gm_align_b32(dst, ub(WEIGHTS_OFFSET), 0, valid, TOP_K * sizeof(float), 0, 0, 0, 0);
      copy_ubuf_to_gm_align_b32(idx, ub<int32_t>(INDICES_OFFSET), 0, valid, TOP_K * sizeof(int32_t), 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
};

// Eight groups of 32. Rank groups by the sum of their two best biased
// scores, keep four groups, then return eight unbiased normalized weights.
template <int ROWS>
class GroupedTile : private Tile<256, 8, ROWS> {
  using Base = Tile<256, 8, ROWS>;
  using Base::BLOCK_FLOATS;
  using Base::CHUNKS;
  using Base::LANES;

  // The grouping is fixed at compile time. Bias affects the sort keys
  // only. Re-gather unbiased FP32 scores before normalizing the winners.
  static constexpr int GROUP_SIZE = ONE_REPEAT_SORT_NUM;
  static constexpr int GROUP_COUNT = 8;
  static constexpr int KEEP_GROUPS = 4;
  static constexpr int KEEP_EXPERTS = 8;
  static constexpr int EXPERTS = GROUP_SIZE * GROUP_COUNT;
  static constexpr uint64_t RESULT_MASK = ~0ULL >> (LANES - ROWS * KEEP_EXPERTS);
  static constexpr int GROUP_PAIR_BYTES = 2 * GROUP_SIZE * sizeof(float);
  static constexpr int ROW_BYTES = EXPERTS * sizeof(float);
  static constexpr int GROUP_KEY_BYTES = GROUP_SIZE * sizeof(float);

  // Group scratch begins after the base tile's first four dense buffers.
  // Hardware sort needs 32 keys even when there are only 4 or 8 live groups.
  enum GroupOffset : uint32_t {
    RAW_OFFSET = 4 * ROWS * ROW_BYTES,
    RAW_BIAS_OFFSET = RAW_OFFSET + ROWS * ROW_BYTES / 2,
    BIAS_OFFSET = RAW_BIAS_OFFSET + ROW_BYTES / 2,
    EXPERT_BYTES_OFFSET = BIAS_OFFSET + ROW_BYTES,
    GROUP_BYTES_OFFSET = EXPERT_BYTES_OFFSET + ROWS * ROW_BYTES,
    LANE_BYTES_OFFSET = GROUP_BYTES_OFFSET + ROWS * GROUP_KEY_BYTES,
    METRICS_OFFSET = LANE_BYTES_OFFSET + REPEAT_BYTES,
    SELECTED_OFFSET = METRICS_OFFSET + ROWS * GROUP_KEY_BYTES,
    GROUP_KEYS_OFFSET = SELECTED_OFFSET + ROWS * GROUP_KEY_BYTES,
    RANKED_OFFSET = GROUP_KEYS_OFFSET + ROWS * GROUP_KEY_BYTES,
    SELECTED_GROUPS_OFFSET = RANKED_OFFSET + ROWS * 2 * GROUP_KEY_BYTES,
    ADDRESSES_OFFSET = SELECTED_GROUPS_OFFSET + ROWS * BLOCK_BYTES,
    CANDIDATES_OFFSET = ADDRESSES_OFFSET + ROWS * 2 * REPEAT_BYTES,
    WINNERS_OFFSET = CANDIDATES_OFFSET + ROWS * REPEAT_BYTES,
    WINNER_IDS_OFFSET = WINNERS_OFFSET + ROWS * REPEAT_BYTES,
    PACKED_OFFSET = WINNER_IDS_OFFSET + ROWS * BLOCK_BYTES
  };
  static_assert(PACKED_OFFSET + ROWS * BLOCK_BYTES <= Base::REGION_BYTES);

 public:
  __aicore__ static inline void init_groups(GM_ADDR bias) {
    copy_gm_to_ubuf(ub<bfloat16_t>(RAW_BIAS_OFFSET), reinterpret_cast<__gm__ bfloat16_t*>(bias), 0, 1,
                    ROW_BYTES / (2 * BLOCK_BYTES), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // Materialize the byte offset of every logical expert once per core.
    auto offsets = ub<int32_t>(EXPERT_BYTES_OFFSET);
    set_vector_mask(0, ~0ULL);
    for (int i = 0; i < CHUNKS; ++i) {
      vector_dup(offsets + i * LANES, i * static_cast<int>(REPEAT_BYTES), 1, 1, 1, 8, 8);
    }
    // One bit plane per masked add gives [0,4,...,252] in each repeat.
    constexpr uint64_t BIT_PLANES[] = {0xaaaaaaaaaaaaaaaaULL, 0xccccccccccccccccULL, 0xf0f0f0f0f0f0f0f0ULL,
                                       0xff00ff00ff00ff00ULL, 0xffff0000ffff0000ULL, 0xffffffff00000000ULL};
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      pipe_barrier(PIPE_V);
      set_vector_mask(0, BIT_PLANES[j]);
      vadds(offsets, offsets, static_cast<int>(sizeof(float)) << j, CHUNKS, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    // A row's payloads are offsets into the entire tile. This lets
    // all winners use one gather regardless of their source group.
    set_vector_mask(0, ~0ULL);
    for (int i = 1; i < ROWS; ++i) {
      vadds(offsets + i * EXPERTS, offsets, i * ROW_BYTES, CHUNKS, 1, 1, 8, 8);
    }
    auto groups = ub<int32_t>(GROUP_BYTES_OFFSET);
    set_vector_mask(0, 0xffffff00ULL);
    vector_dup(groups, 0, ROWS, 1, 1, 4, 8);
    set_vector_mask(0, 0xff);
    vmuls(groups, offsets, GROUP_PAIR_BYTES / static_cast<int>(sizeof(float)), 1, 1, 1, 8, 8);
    if constexpr (ROWS > 1) {
      pipe_barrier(PIPE_V);
      for (int i = 1; i < ROWS; ++i) {
        vadds(groups + i * GROUP_SIZE, groups, i * 2 * ROW_BYTES, 1, 1, 1, 8, 8);
      }
    }
    // Repeat the offsets of the first eight pairs for each selected group.
    set_vector_mask(0, ~0ULL);
    auto lane = ub<int32_t>(LANE_BYTES_OFFSET);
    vadds(lane, offsets, 0, 1, 1, 0, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vconv_bf162f32(ub(BIAS_OFFSET), ub<bfloat16_t>(RAW_BIAS_OFFSET), CHUNKS, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    // Alternate blocks add 32 bytes to index both halves of each prefix.
    set_vector_mask(0, 0xff00ff00ff00ff00ULL);
    vadds(lane, lane, static_cast<int>(BLOCK_BYTES), 1, 1, 1, 8, 8);
    set_vector_mask(0, 0xffffffffULL);
    vector_dup(ub<int32_t>(METRICS_OFFSET), FLOAT32_NEG_INF, ROWS, 1, 1, 4, 8);
    vector_dup(ub<int32_t>(GROUP_KEYS_OFFSET), FLOAT32_NEG_INF, ROWS, 1, 1, 4, 8);
    vector_dup(ub<int32_t>(SELECTED_OFFSET), 0, ROWS, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
  }

 private:
  template <int COUNT, int STRIDE>
  __aicore__ static inline void extract_payloads(uint32_t dst, uint32_t src) {
    set_mask_count();
    set_vector_mask(0, 2 * COUNT);
#pragma clang loop unroll_count(2)
    for (int i = 0; i < ROWS; ++i) {
      vreducev2(ub<uint32_t>(dst) + i * STRIDE, ub<uint32_t>(src) + i * 2 * GROUP_SIZE,
                ub<uint32_t>(Base::INPUT_OFFSET), 1, 1, 2, 8, 0);
    }
    set_mask_norm();
    pipe_barrier(PIPE_V);
  }

  __aicore__ static inline void select_groups() {
    auto pairs = ub(Base::PAIRS_OFFSET);
    set_vector_mask(0, ~0ULL);
    for (int i = 0; i < ROWS; ++i) {
      vadd(ub(Base::WORK_OFFSET) + i * EXPERTS, ub(Base::SCORES_OFFSET) + i * EXPERTS, ub(BIAS_OFFSET), CHUNKS, 1, 1, 1,
           8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vbitsort(pairs, ub(Base::WORK_OFFSET), ub<uint32_t>(EXPERT_BYTES_OFFSET), ROWS * GROUP_COUNT);
    pipe_barrier(PIPE_V);
    // Lanes 0 and 2 hold the two leading scores of each sorted group.
    set_vector_mask(0, 0x5);
    for (int i = 0; i < ROWS; ++i) {
      vcadd(ub(METRICS_OFFSET) + i * GROUP_SIZE, pairs + i * 2 * EXPERTS, GROUP_COUNT, 1, 1, 8, 0);
    }
    pipe_barrier(PIPE_V);
    vbitsort(ub(RANKED_OFFSET), ub(METRICS_OFFSET), ub<uint32_t>(GROUP_BYTES_OFFSET), ROWS);
    pipe_barrier(PIPE_V);
    extract_payloads<KEEP_GROUPS, GROUP_SIZE>(SELECTED_OFFSET, RANKED_OFFSET);
    // Stable merging requires logical group order even when group scores differ.
    auto keys = ub(GROUP_KEYS_OFFSET);
    set_vector_mask(0, (1ULL << KEEP_GROUPS) - 1);
    vconv_s322f32(keys, ub<int32_t>(SELECTED_OFFSET), ROWS, 1, 1, 4, 4);
    pipe_barrier(PIPE_V);
    vmuls(keys, keys, -1.0f, ROWS, 1, 1, 4, 4);
    pipe_barrier(PIPE_V);
    vbitsort(ub(RANKED_OFFSET), keys, ub<uint32_t>(SELECTED_OFFSET), ROWS);
    pipe_barrier(PIPE_V);
    extract_payloads<KEEP_GROUPS, BLOCK_FLOATS>(SELECTED_GROUPS_OFFSET, RANKED_OFFSET);
  }

  __aicore__ static inline void merge_groups() {
    // At most eight experts from a single group can survive. Gather exactly
    // these four sorted prefixes, each consisting of two blocks of pairs.
    auto addr = ub<uint32_t>(ADDRESSES_OFFSET);
    auto group = ub<uint32_t>(SELECTED_GROUPS_OFFSET);
    set_vector_mask(0, ~0ULL);
    // VBR replicates a group base to eight lanes. Two such blocks
    // cover its eight interleaved pairs. Only four of the eight
    // broadcast group bases per row contribute to the gather.
    vbrcb(addr, group, 2, 16, ROWS);
    vbrcb(addr + BLOCK_FLOATS, group, 2, 16, ROWS);
    pipe_barrier(PIPE_V);
    vadd(ub<int32_t>(ADDRESSES_OFFSET), ub<int32_t>(ADDRESSES_OFFSET), ub<int32_t>(LANE_BYTES_OFFSET), ROWS, 1, 1, 1,
         16, 16, 0);
    pipe_barrier(PIPE_V);
    for (int i = 0; i < ROWS; ++i) {
      vgather(ub<uint32_t>(CANDIDATES_OFFSET) + i * LANES, addr + i * 2 * LANES,
              static_cast<uint32_t>(Base::PAIRS_OFFSET), 8, 1);
    }
    pipe_barrier(PIPE_V);
    Base::template merge_runs<KEEP_GROUPS, KEEP_EXPERTS, ROWS>(ub(WINNERS_OFFSET), ub(CANDIDATES_OFFSET));
    pipe_barrier(PIPE_V);
    extract_payloads<KEEP_EXPERTS, BLOCK_FLOATS>(WINNER_IDS_OFFSET, WINNERS_OFFSET);
    set_vector_mask(0, RESULT_MASK);
    auto index = ub<uint32_t>(WINNER_IDS_OFFSET);
    vgather(ub<uint32_t>(Base::VALUES_OFFSET), index, static_cast<uint32_t>(Base::SCORES_OFFSET), 8, 1);
    vgather(ub<uint32_t>(Base::INDICES_OFFSET), index, static_cast<uint32_t>(Base::ROUTES_OFFSET), 8, 1);
  }

 public:
  __aicore__ static __attribute__((noinline)) void process_tile(GM_ADDR x, GM_ADDR table, GM_ADDR y, GM_ADDR ids,
                                                                int64_t row, int64_t period, bool sigmoid, int valid) {
    if constexpr (ROWS > 1) {
      // Only a short last tile needs padding. Each repeat initializes
      // 128 BF16 elements by writing the zeros in packed pairs.
      if (valid < ROWS) {
        set_vector_mask(0, ~0ULL);
        vector_dup(ub<int32_t>(RAW_OFFSET), 0, ROWS * CHUNKS / 2, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf(ub<bfloat16_t>(RAW_OFFSET), reinterpret_cast<__gm__ bfloat16_t*>(x) + row * EXPERTS, 0, 1,
                    valid * ROW_BYTES / (2 * BLOCK_BYTES), 0, 0);
    Base::load_routes(table, row, period);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0, ~0ULL);
    vconv_bf162f32(ub(Base::INPUT_OFFSET), ub<bfloat16_t>(RAW_OFFSET), ROWS * CHUNKS, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    if (sigmoid) {
      Base::apply_sigmoid();
    } else {
      Base::template apply_softmax<true>();
    }
    pipe_barrier(PIPE_V);
    select_groups();
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    merge_groups();
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_V);
    Base::normalize_values();
    pipe_barrier(PIPE_V);
    set_vector_mask(0, RESULT_MASK);
    vconv_f322bf16r(ub<bfloat16_t>(PACKED_OFFSET), ub(Base::WEIGHTS_OFFSET), 1, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto dst = reinterpret_cast<__gm__ bfloat16_t*>(y) + row * KEEP_EXPERTS;
    auto idx = reinterpret_cast<__gm__ int32_t*>(ids) + row * KEEP_EXPERTS;
    copy_ubuf_to_gm_align_b16(dst, ub<bfloat16_t>(PACKED_OFFSET), 0, 1, valid * KEEP_EXPERTS * sizeof(bfloat16_t), 0, 0,
                              0, 0);
    copy_ubuf_to_gm(idx, ub<int32_t>(Base::INDICES_OFFSET), 0, 1, valid, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  }
};

// All tiling keys use the same grid-stride loop and tail handling. Event 0
// protects reuse of the input and result buffers across adjacent tiles.
// Event 1 synchronizes short-lived copies within a single tile.
template <int EXPERTS, int TOP_K, bool GROUPED = false>
struct Route {
  static_assert(!GROUPED || (EXPERTS == 256 && TOP_K == 8));

  template <int ROWS>
  __aicore__ static inline void run(GM_ADDR x, GM_ADDR bias, GM_ADDR table, GM_ADDR y, GM_ADDR ids, int64_t rows,
                                    int64_t period, bool sigmoid) {
    set_mask_norm();
    if constexpr (GROUPED) {
      GroupedTile<ROWS>::init_groups(bias);
    }
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    for (int64_t row = GetBlockIdx() * ROWS; row < rows; row += GetBlockNum() * ROWS) {
      const int valid = ROWS == 1 || row + ROWS <= rows ? ROWS : static_cast<int>(rows - row);
      if constexpr (GROUPED) {
        GroupedTile<ROWS>::process_tile(x, table, y, ids, row, period, sigmoid, valid);
      } else {
        Tile<EXPERTS, TOP_K, ROWS>::process_tile(x, table, y, ids, row, period, sigmoid, valid);
      }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
  }

  __aicore__ static inline void process(GM_ADDR x, GM_ADDR table, GM_ADDR y, GM_ADDR ids, GM_ADDR tiling,
                                        GM_ADDR bias = nullptr) {
    // All four fields come from the host descriptor. Widen dimensions
    // before calculating element offsets for large routing tables.
    const auto* t = reinterpret_cast<__gm__ MoeGatingTopKHashA3EplbTilingData*>(tiling);
    const int64_t rows = t->row_count;
    const int64_t period = t->routing_table_rows;
    const bool sigmoid = t->norm_type == NORM_TYPE_SIGMOID;
    if (t->tile_rows == 8) {
      run<8>(x, bias, table, y, ids, rows, period, sigmoid);
    } else if (t->tile_rows == 4) {
      run<4>(x, bias, table, y, ids, rows, period, sigmoid);
    } else {
      run<1>(x, bias, table, y, ids, rows, period, sigmoid);
    }
  }
};
}  // namespace MoeGatingTopKHash::A3Eplb
#endif  // VLLM_ASCEND_MOE_GATING_TOP_K_HASH_A3_EPLB_H
