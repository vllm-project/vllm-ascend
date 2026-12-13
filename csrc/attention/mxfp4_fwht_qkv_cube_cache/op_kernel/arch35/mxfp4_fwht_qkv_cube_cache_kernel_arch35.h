// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "mxfp4_fwht_qkv_cube_cache_common_arch35.h"

#if defined(__DAV_CUBE__)
  #include "mxfp4_fwht_qkv_cube_cache_cube_arch35.h"
#elif defined(__DAV_VEC__)
  #include "mxfp4_fwht_qkv_cube_cache_vector_arch35.h"
#endif

namespace {
using namespace vllm_ascend::mxfp4;

struct QkvBuffers {
  using Address = GM_ADDR;
  Address q, k, v, reciprocal, vScales, slots;
  Address qPacked, qScales, kCache, vCache, kScaleCache, vScaleCache;
};

class Mxfp4QkvPrepareKernel {
 public:
  __aicore__ inline void Init(const QkvBuffers& buffers, uint32_t tokens, uint32_t qHeads, uint32_t kvHeads,
                              uint64_t pitch, uint64_t slotCapacity, uint32_t flags, uint32_t split, uint32_t sparse) {
    buffers_ = buffers;
    tokens_ = tokens;
    qHeads_ = qHeads;
    kvHeads_ = kvHeads;
    const auto pageShift = static_cast<uint8_t>(flags & PAGE_SHIFT_MASK);
    layout_ = {pitch,
               slotCapacity,
               (flags & SLOTS_INT32_FLAG) != 0,
               (flags & N2TGD_FLAG) != 0,
               pageShift,
               static_cast<uint16_t>((1U << pageShift) - 1)};
    shortRuns_ = sparse != 0 && (layout_.slots_int32 ? UsesShortCacheRuns<int32_t>(buffers.slots, tokens)
                                                              : UsesShortCacheRuns<int64_t>(buffers.slots, tokens));
    const uint32_t packedSplit = shortRuns_ ? sparse : split;
    split_ = {packedSplit & CORE_COUNT_MASK, (packedSplit >> CORE_COUNT_BITS) & CORE_COUNT_MASK,
              packedSplit >> (2 * CORE_COUNT_BITS)};
    core_ = GetBlockIdx();
#if defined(__DAV_VEC__)
    core_ /= kVectorSubBlocks;
#endif
  }

  template <uint32_t Rows, CacheLayout Kind, bool WriteVScale>
  __aicore__ inline void Process(GM_ADDR qkRotation, GM_ADDR vRotation, bool rotateV) {
    const uint32_t kvRows = tokens_ * kvHeads_;
    if (core_ < split_.q_blocks) {
      ProcessLane<Rows, false, false, CacheLayout::PA_NZ>(
          qkRotation, buffers_.q, buffers_.qPacked, buffers_.qScales, tokens_ * qHeads_, core_, split_.q_blocks, qHeads_);
    } else if (core_ < split_.q_blocks + split_.k_blocks) {
      ProcessLane<Rows, false, true, Kind>(qkRotation, buffers_.k, buffers_.kCache, buffers_.kScaleCache, kvRows,
                                           core_ - split_.q_blocks, split_.k_blocks, kvHeads_);
    } else {
      ProcessLane<Rows, true, true, Kind, WriteVScale>(vRotation, buffers_.v, buffers_.vCache, buffers_.vScaleCache, kvRows,
                                          core_ - split_.q_blocks - split_.k_blocks, split_.v_blocks, kvHeads_,
                                          rotateV);
    }
  }

 private:
  template <typename Slot>
  __aicore__ static inline bool UsesShortCacheRuns(GM_ADDR slots, uint32_t tokens) {
    GlobalTensor<Slot> mapping;
    mapping.SetGlobalBuffer(reinterpret_cast<__gm__ Slot*>(slots));
    constexpr uint32_t probes = 3;
    constexpr uint32_t majority = probes / 2 + 1;
    uint32_t breaks = 0;
    for (uint32_t probe = 1; probe <= probes; ++probe) {
      const uint64_t next = static_cast<uint64_t>(tokens) * probe / (probes + 1);
      if (next == 0) {
        continue;
      }
      // The slot buffer can be rewritten in place between ACLGraph replays.
      DataCacheCleanAndInvalid<Slot, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(mapping[next - 1]);
      DataCacheCleanAndInvalid<Slot, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(mapping[next]);
      const int64_t previous = mapping.GetValue(next - 1);
      const int64_t current = mapping.GetValue(next);
      breaks += previous < 0 || current < 0 || current - previous != 1;
    }
    return breaks >= majority;
  }

  template <uint32_t Rows, bool StaticV, bool WriteCache, CacheLayout Kind, bool WriteVScale = false>
  __aicore__ inline void ProcessLane(GM_ADDR rotation, GM_ADDR input, GM_ADDR output, GM_ADDR scales, uint32_t rows,
                                     uint32_t core,
                                     uint32_t cores, uint32_t qHeads, bool rotate = true) {
    const uint32_t tiles = 1 + (rows - 1) / Rows;
    uint32_t first = core;
    uint32_t last = core + 1;
    if (Rows != TINY_TILE_ROWS) {
      // The 32-bit products are safe when even the largest core partition
      // uses fewer blocks than there are rows in a tile.
      if (cores < Rows) {
        first = core * tiles / cores;
        last = (core + 1) * tiles / cores;
      } else {
        first = static_cast<uint64_t>(core) * tiles / cores;
        last = static_cast<uint64_t>(core + 1) * tiles / cores;
      }
    }
    if (first == last) {
      return;
    }
#if defined(__DAV_CUBE__)
    if constexpr (StaticV) {
      if (!rotate) {
        return;
      }
    }
    CubeRotationKernel<Rows>::PrefetchRotation(rotation);
    CubeRotationKernel<Rows> cube;
    cube.Init(input, rows, first, last);
    cube.Process(rotation);
#elif defined(__DAV_VEC__)
    VectorQuantizationKernel<Rows, StaticV, WriteCache, Kind, WriteVScale> vector;
    vector.Init(output, scales, buffers_.reciprocal, buffers_.slots, buffers_.vScales, rows, first, last, kvHeads_,
                qHeads, tokens_, layout_, shortRuns_);
    vector.Process(input, rotate);
#endif
  }

  QkvBuffers buffers_;
  uint32_t tokens_, qHeads_, kvHeads_;
  CubeCacheLayout layout_;
  CubeCoreSplit split_;
  uint32_t core_;
  bool shortRuns_;
};
}  // namespace
