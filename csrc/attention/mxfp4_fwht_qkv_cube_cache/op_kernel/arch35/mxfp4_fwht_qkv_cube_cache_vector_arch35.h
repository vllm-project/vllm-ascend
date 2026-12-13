// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "mxfp4_fwht_qkv_cube_cache_common_arch35.h"
#include "vf/mxfp4_fwht_qkv_cube_cache_vf.cpp"

namespace vllm_ascend::mxfp4 {

constexpr uint32_t kDmaBytes = 32;
constexpr uint32_t kKScaleSegment = 16;
constexpr uint32_t kVScaleGroupShift = 6;
constexpr uint32_t kVScaleGroupTokens = 1U << kVScaleGroupShift;

template <uint32_t Rows, bool StaticV, bool WriteCache, CacheLayout Kind, bool WriteVScale, uint32_t OutputSlots>
struct QuantizeUbLayout : TileLayout<Rows> {
  using Tile = TileLayout<Rows>;
  static constexpr uint32_t packedElements = Tile::halfRows * kPackedWidth;
  static constexpr uint32_t scaleStride =
      WriteCache && Kind == CacheLayout::PA_NZ ? kScaleBankBytes : kPaddedScaleBytes;
  static constexpr uint32_t scaleElements = StaticV ? 0 : Tile::halfRows * scaleStride;
  static constexpr uint32_t scalesOffset = Tile::packedOffset + OutputSlots * packedElements;
  static constexpr uint32_t reciprocalOffset = scalesOffset + OutputSlots * scaleElements;
  static constexpr uint32_t maxVScaleElements = MAX_CUBE_KV_HEADS * kWidth;
  static constexpr uint32_t slotsOffset = reciprocalOffset + (StaticV ? maxVScaleElements * sizeof(bfloat16_t) : 0);
  // A half tile can read one preceding slot. Round up to a DMA block.
  static constexpr uint32_t slotBytes =
      WriteCache ? (Tile::halfRows * sizeof(int64_t) + kDmaBytes) / kDmaBytes * kDmaBytes : 0;
  static constexpr uint32_t duplicatedScalesOffset = slotsOffset + slotBytes;
  static constexpr uint32_t ubEnd =
      duplicatedScalesOffset + (WriteVScale ? maxVScaleElements * kScalePairBytes : 0);
  // Ascend C excludes the reserved region from TOTAL_UB_SIZE on 3510.
  static_assert(ubEnd < TOTAL_UB_SIZE, "MXFP4 Cube epilogue exceeds usable unified buffer");
  static_assert(maxVScaleElements <= Tile::packedOffset, "V scale setup scratch must fit in the input slots");
};

// DMA burst lengths/strides are in 32-byte blocks except DataCopyPad's
// short K-scale payloads. Bounds also cover 64 local KV heads and 1024 tokens.
static_assert(MAX_CACHE_PAGE_TOKENS - 1 <= UINT16_MAX);
static_assert(MAX_CUBE_KV_HEADS * kPackedWidth / kDmaBytes <= UINT16_MAX);
static_assert(MAX_CUBE_KV_HEADS * kScalePairs <= UINT16_MAX);
static_assert((MAX_CACHE_PAGE_TOKENS - 1) * kScalesPerRow <= UINT16_MAX);
static_assert(MAX_CUBE_KV_HEADS * kWidth * kScalePairBytes / kDmaBytes <= UINT16_MAX);
static_assert((MAX_CACHE_PAGE_TOKENS / kVScaleGroupTokens - 1) * kWidth * kScalePairBytes / kDmaBytes <= UINT16_MAX);
static_assert((MAX_CACHE_PAGE_TOKENS - 1) * kPackedWidth / kDmaBytes <= UINT16_MAX);
static_assert(MEDIUM_TILE_ROWS / kVectorSubBlocks * kPackedWidth / kDmaBytes <= UINT16_MAX);

template <uint32_t Rows, bool StaticV, bool WriteCache, CacheLayout Kind, bool WriteVScale>
class VectorQuantizationKernel {
  static_assert(!WriteVScale || (StaticV && WriteCache));

 public:
  __aicore__ inline void Init(GM_ADDR output, GM_ADDR scales, GM_ADDR reciprocal, GM_ADDR slotMapping, GM_ADDR vScales,
                              uint32_t rows, uint32_t first, uint32_t last, uint32_t kvHeads, uint32_t qHeads,
                              uint32_t tokens, const CubeCacheLayout& layout, bool shortRuns) {
    rows_ = rows;
    first_ = first;
    last_ = last;
    kvHeads_ = kvHeads;
    qHeads_ = qHeads;
    tokens_ = tokens;
    subBlock_ = GetSubBlockIdx();
    cacheLayout_ = layout;
    shortRuns_ = shortRuns;
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output));
    if constexpr (!StaticV || WriteVScale) {
      scalesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(scales));
    }
    if constexpr (WriteCache) {
      if (cacheLayout_.slots_int32) {
        slots32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
      } else {
        slots64Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slotMapping));
      }
    }
    InitBuffer();
    if constexpr (WriteVScale) {
      if (shortRuns_) {
        firstScaleGroup_ = UINT64_MAX;
        for (uint32_t word = 0; word < kScaleWindowWords; ++word) {
          writtenScaleGroups_[word] = 0;
        }
      }
    }
    if constexpr (StaticV) {
      if (TileRow(first_) < rows_) {
        LoadStaticScales(vScales, reciprocal);
      }
    }
  }

  __aicore__ inline void Process(GM_ADDR input, bool rotate) {
    if constexpr (StaticV) {
      if (!rotate) {
        unrotatedInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
        ProcessTiles<false>();
        return;
      }
    }
    ProcessTiles<true>();
  }

 private:
  template <bool Rotate>
  __aicore__ inline void ProcessTiles() {
    constexpr uint32_t inputSlots = Rows == TINY_TILE_ROWS ? 1 : kSlots;
    if constexpr (Rotate) {
      for (uint32_t slot = 0; slot < inputSlots; ++slot) {
        CrossCoreSetFlag<kCrossCoreMode, PIPE_V>(kFlagFree + slot);
      }
    }
    // The last half may do no work, but it must still release the Cube input slot.
    const uint32_t activeLast = last_ - (TileRow(last_ - 1) >= rows_);
    for (uint32_t tile = first_; tile < activeLast; ++tile) {
      const uint64_t row = TileRow(tile);
      const uint32_t inputSlot = (tile - first_) % kSlots;
      const uint32_t actualRows = rows_ - row < Layout::halfRows ? rows_ - row : Layout::halfRows;
      uint32_t slotOrigin = 0;
      if constexpr (WriteCache && Rows == TINY_TILE_ROWS) {
        // Decode slot DMA uses a separate UB buffer and can run during rotation.
        slotOrigin = CopyIn(row, actualRows);
      }
      if constexpr (Rotate) {
        CrossCoreWaitFlag<kCrossCoreMode, PIPE_V>(kFlagReady + inputSlot);
      } else {
        // The first load reuses the V-scale setup scratch. Later loads can
        // reuse an input bank from an earlier quantization tile.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(input_[inputSlot * Layout::inputElements], unrotatedInputGm_[row * kWidth], actualRows * kWidth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
      }
      if constexpr (WriteCache && Rows != TINY_TILE_ROWS) {
        slotOrigin = CopyIn(row, actualRows);
      }
      const uint32_t outputSlot = (tile - first_) % kOutputSlots;
      const auto outputEvent = outputSlot == 0 ? EVENT_ID0 : EVENT_ID1;
      // An earlier tile's MTE3 transfer owns this output bank until it retires.
      if (tile - first_ >= kOutputSlots) {
        WaitFlag<HardEvent::MTE3_V>(outputEvent);
      }
      RunQuantizeVf(row, actualRows, inputSlot, outputSlot);
      if constexpr (Rotate) {
        CrossCoreSetFlag<kCrossCoreMode, PIPE_V>(kFlagFree + inputSlot);
      }
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
      CopyOut(row, actualRows, slotOrigin, outputSlot);
      if constexpr (WriteCache) {
        // Scalar has finished reading the slot buffer before MTE2 refills it.
        if (tile + 1 < activeLast) {
          SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
          WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }
      }
      SetFlag<HardEvent::MTE3_V>(outputEvent);
    }
    if constexpr (Rotate) {
      if (activeLast != last_) {
        const uint32_t inputSlot = (activeLast - first_) % kSlots;
        CrossCoreWaitFlag<kCrossCoreMode, PIPE_V>(kFlagReady + inputSlot);
        CrossCoreSetFlag<kCrossCoreMode, PIPE_V>(kFlagFree + inputSlot);
      }
    }
    for (uint32_t slot = 0; slot < kOutputSlots && slot < activeLast - first_; ++slot) {
      WaitFlag<HardEvent::MTE3_V>(slot);
    }
  }

  static constexpr uint32_t kOutputSlots = Rows == TINY_TILE_ROWS ? 1 : 2;
  using Layout = QuantizeUbLayout<Rows, StaticV, WriteCache, Kind, WriteVScale, kOutputSlots>;

  __aicore__ inline void InitBuffer() {
    // Cube Fixpipe writes these fixed UB input slots in the two Vector sub-blocks.
    input_ = LocalTensor<bfloat16_t>(TPosition::VECIN, 0, kSlots * Layout::inputElements);
    for (uint32_t bank = 0; bank < kOutputSlots; ++bank) {
      packed_[bank] = LocalTensor<int8_t>(TPosition::VECOUT, Layout::packedOffset + bank * Layout::packedElements,
                                          Layout::packedElements);
      if constexpr (!StaticV) {
        scales_[bank] = LocalTensor<uint8_t>(TPosition::VECOUT, Layout::scalesOffset + bank * Layout::scaleElements,
                                             Layout::scaleElements);
      }
    }
    if constexpr (StaticV) {
      reciprocal_ = LocalTensor<bfloat16_t>(TPosition::VECIN, Layout::reciprocalOffset, kvHeads_ * kWidth);
    }
    if constexpr (WriteCache) {
      slots_ = LocalTensor<int64_t>(TPosition::VECIN, Layout::slotsOffset, Layout::slotBytes / sizeof(int64_t));
      if constexpr (WriteVScale) {
        duplicatedScales_ = LocalTensor<uint8_t>(TPosition::VECOUT, Layout::duplicatedScalesOffset,
                                                 kvHeads_ * kWidth * kScalePairBytes);
      }
    }
  }

  __aicore__ inline void LoadStaticScales(GM_ADDR vScales, GM_ADDR reciprocal) {
    GlobalTensor<bfloat16_t> reciprocalGm;
    reciprocalGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(reciprocal));
    if constexpr (Rows == TINY_TILE_ROWS) {
      DataCopy(reciprocal_, reciprocalGm, kvHeads_ * kWidth);
    }
    if constexpr (WriteVScale) {
      // Use the input slots as scratch before signaling that Cube may write them.
      auto source = input_.ReinterpretCast<uint8_t>();
      GlobalTensor<uint8_t> vScaleGm;
      vScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(vScales));
      DataCopy(source, vScaleGm, kvHeads_ * kWidth);
      SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
      RunDuplicateVScalesVf(source);
    }
    if constexpr (Rows != TINY_TILE_ROWS) {
      DataCopy(reciprocal_, reciprocalGm, kvHeads_ * kWidth);
    }
    if constexpr (Rows != TINY_TILE_ROWS || !WriteVScale) {
      SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
  }

  __aicore__ inline void RunDuplicateVScalesVf(const LocalTensor<uint8_t>& source) {
    asc_vf_call<vf::DuplicateVScalesVf>(reinterpret_cast<__ubuf__ uint8_t*>(duplicatedScales_.GetPhyAddr()),
                                        reinterpret_cast<__ubuf__ uint8_t*>(source.GetPhyAddr()), kvHeads_);
  }

  __aicore__ inline uint64_t TileRow(uint32_t tile) const {
    return static_cast<uint64_t>(tile) * Rows + subBlock_ * Layout::halfRows;
  }

  __aicore__ inline uint32_t CopyIn(uint64_t row, uint32_t actualRows) {
    const uint32_t firstToken = row / kvHeads_;
    // The preceding slot identifies V-scale groups already covered by another tile.
    const uint32_t slotOrigin = WriteVScale && firstToken != 0 ? firstToken - 1 : firstToken;
    const uint32_t slotCount = (row + actualRows - 1) / kvHeads_ + 1 - slotOrigin;
    if (cacheLayout_.slots_int32) {
      DataCopyPad(slots_.ReinterpretCast<int32_t>(), slots32Gm_[slotOrigin],
                  DataCopyExtParams{1, static_cast<uint32_t>(slotCount * sizeof(int32_t)), 0, 0, 0},
                  DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    } else {
      DataCopyPad(slots_, slots64Gm_[slotOrigin],
                  DataCopyExtParams{1, static_cast<uint32_t>(slotCount * sizeof(int64_t)), 0, 0, 0},
                  DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    return slotOrigin;
  }

  __aicore__ inline void RunQuantizeVf(uint64_t row, uint32_t actualRows, uint32_t inputSlot, uint32_t outputSlot) {
    __ubuf__ uint8_t* scaleOutput = nullptr;
    __ubuf__ bfloat16_t* reciprocalInput = nullptr;
    if constexpr (StaticV) {
      reciprocalInput = reinterpret_cast<__ubuf__ bfloat16_t*>(reciprocal_.GetPhyAddr());
    } else {
      scaleOutput = reinterpret_cast<__ubuf__ uint8_t*>(scales_[outputSlot].GetPhyAddr());
    }
    asc_vf_call<vf::QuantizeRowsVf<StaticV, WriteCache && !StaticV && Kind == CacheLayout::PA_NZ>>(
        reinterpret_cast<__ubuf__ bfloat16_t*>(input_[inputSlot * Layout::inputElements].GetPhyAddr()),
        reinterpret_cast<__ubuf__ int8_t*>(packed_[outputSlot].GetPhyAddr()), scaleOutput, reciprocalInput,
        static_cast<uint16_t>(actualRows), StaticV ? row % kvHeads_ : 0, kvHeads_);
  }

  __aicore__ inline void CopyOut(uint64_t row, uint32_t actualRows, uint32_t slotOrigin, uint32_t outputSlot) {
    const auto& packed = packed_[outputSlot];
    if constexpr (WriteCache) {
      WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
      const auto& scales = StaticV ? duplicatedScales_ : scales_[outputSlot];
      if (shortRuns_ && kvHeads_ == 1) {
        if (cacheLayout_.slots_int32) {
          WriteSparseSingleHead<int32_t>(packed, scales, row, actualRows, slotOrigin);
        } else {
          WriteSparseSingleHead<int64_t>(packed, scales, row, actualRows, slotOrigin);
        }
      } else if (shortRuns_) {
        if (cacheLayout_.slots_int32) {
          WriteSparseMultiHead<int32_t>(packed, scales, row, actualRows, slotOrigin);
        } else {
          WriteSparseMultiHead<int64_t>(packed, scales, row, actualRows, slotOrigin);
        }
      } else if (kvHeads_ == 1) {
        WriteCacheTile<true>(outputGm_, scalesGm_, packed, scales, slots_, cacheLayout_, row, actualRows, kvHeads_,
                             slotOrigin);
      } else {
        WriteCacheTile<false>(outputGm_, scalesGm_, packed, scales, slots_, cacheLayout_, row, actualRows, kvHeads_,
                              slotOrigin);
      }
    } else {
      DataCopy(outputGm_[row * kPackedWidth], packed, actualRows * kPackedWidth);
      CopyQueryScales(scalesGm_, scales_[outputSlot], row, actualRows, tokens_, qHeads_, kvHeads_,
                      cacheLayout_.query_scales_n2tgd);
    }
  }

  __aicore__ static inline void CopyQueryScales(const GlobalTensor<uint8_t>& output, const LocalTensor<uint8_t>& scales,
                                                uint64_t firstRow, uint32_t rows, uint32_t tokens, uint32_t qHeads,
                                                uint32_t kvHeads, bool n2tgd) {
    if (!n2tgd || kvHeads == 1) {
      DataCopyPad(output[firstRow * kScalesPerRow], scales,
                  DataCopyExtParams{static_cast<uint16_t>(rows), kScalesPerRow, 0, 0, 0});
      return;
    }
    const uint32_t groupSize = qHeads / kvHeads;
    for (uint32_t index = 0; index < rows;) {
      const uint64_t row = firstRow + index;
      const uint64_t group = row / groupSize;
      const uint32_t headInGroup = row % groupSize;
      const uint32_t remaining = groupSize - headInGroup;
      const uint32_t count = rows - index < remaining ? rows - index : remaining;
      const uint64_t destRow = ((group % kvHeads) * tokens + group / kvHeads) * groupSize + headInGroup;
      DataCopyPad(output[destRow * kScalesPerRow], scales[index * kPaddedScaleBytes],
                  DataCopyExtParams{static_cast<uint16_t>(count), kScalesPerRow, 0, 0, 0});
      index += count;
    }
  }

  __aicore__ static inline int64_t GetSlot(const LocalTensor<int64_t>& slots, uint32_t index, bool int32Slots) {
    return int32Slots ? slots.ReinterpretCast<int32_t>().GetValue(index) : slots.GetValue(index);
  }

  __aicore__ static inline void WriteDensePayload(const GlobalTensor<int8_t>& cache, const LocalTensor<int8_t>& packed,
                                                  uint64_t base, uint32_t pageOffset, uint32_t block, uint32_t heads,
                                                  uint32_t firstHead, uint32_t headCount, uint32_t localRow,
                                                  uint32_t count) {
    constexpr uint32_t rowBlocks = kPackedWidth / kDmaBytes;
    if constexpr (Kind == CacheLayout::PA_BBND) {
      const uint32_t liveRows = count == 1 ? headCount : count * heads;
      DataCopy(cache[base + (pageOffset * heads + firstHead) * kPackedWidth], packed[localRow * kPackedWidth],
               liveRows * kPackedWidth);
    } else if (count == 1) {
      const DataCopyParams scatter{static_cast<uint16_t>(headCount), rowBlocks, 0,
                                   static_cast<uint16_t>((block - 1) * rowBlocks)};
      DataCopy(cache[base + (firstHead * block + pageOffset) * kPackedWidth], packed[localRow * kPackedWidth], scatter);
    } else {
      const DataCopyParams copy{static_cast<uint16_t>(count), rowBlocks, static_cast<uint16_t>((heads - 1) * rowBlocks),
                                0};
      for (uint32_t head = 0; head < headCount; ++head) {
        DataCopy(cache[base + ((firstHead + head) * block + pageOffset) * kPackedWidth],
                 packed[(localRow + head) * kPackedWidth], copy);
      }
    }
  }

  __aicore__ static inline void WriteDenseKScale(const GlobalTensor<uint8_t>& dst, const LocalTensor<uint8_t>& src,
                                                 uint64_t base, uint32_t pageOffset, uint32_t block, uint32_t heads,
                                                 uint32_t firstHead, uint32_t headCount, uint32_t localRow,
                                                 uint32_t count) {
    if constexpr (Kind == CacheLayout::PA_BBND) {
      const uint32_t liveRows = count == 1 ? headCount : count * heads;
      const DataCopyExtParams copy{static_cast<uint16_t>(liveRows), kScalesPerRow, 0, 0, 0};
      DataCopyPad(dst[base + (pageOffset * heads + firstHead) * kScalesPerRow], src[localRow * kPaddedScaleBytes],
                  copy);
    } else if (count == 1) {
      const DataCopyExtParams copy{static_cast<uint16_t>(headCount), kScalesPerRow, 0, (block - 1) * kScalesPerRow, 0};
      DataCopyPad(dst[base + (firstHead * block + pageOffset) * kScalesPerRow], src[localRow * kPaddedScaleBytes],
                  copy);
    } else {
      const DataCopyExtParams copy{static_cast<uint16_t>(count), kScalesPerRow, heads - 1, 0, 0};
      for (uint32_t head = 0; head < headCount; ++head) {
        DataCopyPad(dst[base + ((firstHead + head) * block + pageOffset) * kScalesPerRow],
                    src[(localRow + head) * kPaddedScaleBytes], copy);
      }
    }
  }

  template <bool SingleHead>
  __aicore__ static inline void WriteCacheTile(const GlobalTensor<int8_t>& cache,
                                               const GlobalTensor<uint8_t>& cacheScale,
                                               const LocalTensor<int8_t>& packed, const LocalTensor<uint8_t>& scale,
                                               const LocalTensor<int64_t>& slots, const CubeCacheLayout& layout,
                                               uint64_t row, uint32_t rows, uint32_t kvHeads, uint32_t slotOrigin) {
    const uint32_t heads = SingleHead ? 1 : kvHeads;
    const uint32_t mask = layout.page_tokens_mask;
    const uint32_t shift = layout.page_tokens_shift;
    const uint32_t block = mask + 1;
    constexpr uint32_t fragmentsPerHead = kPackedWidth / kDmaBytes;
    const uint64_t endRow = row + rows;
    const uint32_t lastToken = (endRow - 1) / heads;
    uint32_t token = row / heads;
    uint32_t firstHead = row % heads;

    while (token <= lastToken) {
      const uint32_t slotIndex = token - slotOrigin;
      const uint64_t slot = static_cast<uint64_t>(GetSlot(slots, slotIndex, layout.slots_int32));
      if (slot >= layout.slot_capacity) {
        ++token;
        firstHead = 0;
        continue;
      }

      const uint64_t tokenRow = static_cast<uint64_t>(token) * heads;
      const uint32_t localRow = tokenRow + firstHead - row;
      const uint32_t availableHeads = endRow - tokenRow < heads ? endRow - tokenRow : heads;
      const uint32_t headCount = availableHeads - firstHead;
      const uint32_t pageOffset = slot & mask;
      const uint64_t base = (slot >> shift) * layout.page_stride_bytes;
      uint32_t count = 1;
      if (headCount == heads) {
        const uint32_t fullTokens = endRow / heads - token;
        while (count < fullTokens && count < block - pageOffset &&
               static_cast<uint64_t>(GetSlot(slots, slotIndex + count, layout.slots_int32)) == slot + count) {
          ++count;
        }
      }

      if constexpr (Kind == CacheLayout::PA_NZ) {
        const uint64_t dst = base + firstHead * kPackedWidth * block + pageOffset * kDmaBytes;
        if (count == 1) {
          // A token's live heads are contiguous in UB and uniformly strided in
          // PA_NZ.
          const DataCopyParams fragments{static_cast<uint16_t>(headCount * fragmentsPerHead), 1, 0,
                                         static_cast<uint16_t>(mask)};
          DataCopy(cache[dst], packed[localRow * kPackedWidth], fragments);
        } else {
          const DataCopyParams packedCopy{static_cast<uint16_t>(count), 1,
                                          static_cast<uint16_t>(heads * fragmentsPerHead - 1), 0};
          for (uint32_t frag = 0; frag < headCount * fragmentsPerHead; ++frag) {
            DataCopy(cache[dst + frag * kDmaBytes * block], packed[localRow * kPackedWidth + frag * kDmaBytes],
                     packedCopy);
          }
        }

      } else {
        WriteDensePayload(cache, packed, base, pageOffset, block, heads, firstHead, headCount, localRow, count);
      }

      if constexpr (WriteVScale) {
        const uint32_t groupsPerBlock = block / kVScaleGroupTokens;
        const uint64_t previous = token == 0 ? UINT64_MAX : GetSlot(slots, slotIndex - 1, layout.slots_int32);
        // Converting padding slots to unsigned moves them beyond all valid scale pairs.
        const uint32_t start = (previous >> kVScaleGroupShift) == (slot >> kVScaleGroupShift)
                                   ? kVScaleGroupTokens - pageOffset % kVScaleGroupTokens
                                   : 0;
        constexpr uint32_t scaleRowBytes = kWidth * kScalePairBytes;
        if constexpr (Kind == CacheLayout::PA_NZ) {
          const DataCopyParams copy{static_cast<uint16_t>(headCount * scaleRowBytes / kDmaBytes), 1, 0,
                                    static_cast<uint16_t>(groupsPerBlock - 1)};
          for (uint32_t offset = start; offset < count;
               offset += kVScaleGroupTokens - (pageOffset + offset) % kVScaleGroupTokens) {
            const uint32_t group = (pageOffset + offset) >> kVScaleGroupShift;
            const uint64_t dst = base + firstHead * groupsPerBlock * scaleRowBytes + group * kDmaBytes;
            DataCopy(cacheScale[dst], scale[firstHead * scaleRowBytes], copy);
          }
        } else {
          const DataCopyParams copy{static_cast<uint16_t>(headCount), scaleRowBytes / kDmaBytes, 0,
                                    static_cast<uint16_t>((groupsPerBlock - 1) * scaleRowBytes / kDmaBytes)};
          for (uint32_t offset = start; offset < count;
               offset += kVScaleGroupTokens - (pageOffset + offset) % kVScaleGroupTokens) {
            const uint32_t group = (pageOffset + offset) >> kVScaleGroupShift;
            if constexpr (Kind == CacheLayout::PA_BBND) {
              const uint64_t dst = base + (group * heads + firstHead) * scaleRowBytes;
              DataCopy(cacheScale[dst], scale[firstHead * scaleRowBytes], headCount * scaleRowBytes);
            } else {
              const uint64_t dst = base + (firstHead * groupsPerBlock + group) * scaleRowBytes;
              DataCopy(cacheScale[dst], scale[firstHead * scaleRowBytes], copy);
            }
          }
        }
      } else if constexpr (!StaticV && Kind != CacheLayout::PA_NZ) {
        WriteDenseKScale(cacheScale, scale, base, pageOffset, block, heads, firstHead, headCount, localRow, count);
      } else if constexpr (!StaticV) {
        for (uint32_t offset = 0; offset < count;) {
          const uint32_t position = pageOffset + offset;
          const uint32_t withinSegment = position % kKScaleSegment;
          const uint32_t segmentRemaining = kKScaleSegment - withinSegment;
          const uint32_t length = count - offset < segmentRemaining ? count - offset : segmentRemaining;
          const uint64_t segment =
              base + (firstHead * block + position - withinSegment) * kScalesPerRow + withinSegment * kScalePairBytes;
          const uint32_t firstRow = localRow + offset * heads;
          for (uint32_t head = 0; head < headCount; ++head) {
            const uint64_t scaleDst = segment + head * block * kScalesPerRow;
            const uint32_t scaleSrc = (firstRow + head) * kScaleBankBytes;
            if (length == 1) {
              // Four aligned UB blocks scatter the two-byte pairs in a single
              // DMA.
              const DataCopyExtParams pairCopy{kScalePairs, kScalePairBytes, 0, (kKScaleSegment - 1) * kScalePairBytes,
                                               0};
              DataCopyPad(cacheScale[scaleDst], scale[scaleSrc], pairCopy);
            } else {
              const DataCopyExtParams pairCopy{static_cast<uint16_t>(length), kScalePairBytes, heads * kScalePairs - 1,
                                               0, 0};
              for (uint32_t pair = 0; pair < kScalePairs; ++pair) {
                DataCopyPad(cacheScale[scaleDst + pair * kKScaleSegment * kScalePairBytes],
                            scale[scaleSrc + pair * kPaddedScaleBytes], pairCopy);
              }
            }
          }
          offset += length;
        }
      }
      token += count;
      firstHead = 0;
    }
  }

  static constexpr uint32_t kScaleWindowWords = 4;
  static constexpr uint32_t kScaleWordBits = 64;

  __aicore__ inline bool ShouldWriteVScale(uint64_t group) {
    if (firstScaleGroup_ == UINT64_MAX) {
      firstScaleGroup_ = group / (kScaleWindowWords * kScaleWordBits) * (kScaleWindowWords * kScaleWordBits);
    }
    const uint64_t relative = group - firstScaleGroup_;
    if (relative >= kScaleWindowWords * kScaleWordBits) {
      return true;
    }
    auto& written = writtenScaleGroups_[relative / kScaleWordBits];
    const uint64_t bit = uint64_t{1} << (relative % kScaleWordBits);
    const bool firstWrite = (written & bit) == 0;
    written |= bit;
    return firstWrite;
  }

  template <typename Slot>
  __aicore__ inline void WriteSparseSingleHead(const LocalTensor<int8_t>& packed, const LocalTensor<uint8_t>& scales,
                                               uint64_t row, uint32_t rows, uint32_t slotOrigin) {
    const auto slots = slots_.ReinterpretCast<Slot>();
    const uint32_t mask = cacheLayout_.page_tokens_mask;
    const uint32_t shift = cacheLayout_.page_tokens_shift;
    const uint32_t block = mask + 1;
    constexpr uint32_t fragments = kPackedWidth / kDmaBytes;
    constexpr uint32_t scaleBytes = kWidth * kScalePairBytes;
    const uint32_t groupsPerBlock = block / kVScaleGroupTokens;

    const DataCopyParams payloadCopy{fragments, 1, 0, static_cast<uint16_t>(mask)};
    const DataCopyParams vScaleCopy{scaleBytes / kDmaBytes, 1, 0, static_cast<uint16_t>(groupsPerBlock - 1)};
    const DataCopyExtParams kScaleCopy{kScalePairs, kScalePairBytes, 0, (kKScaleSegment - 1) * kScalePairBytes, 0};
    const DataCopyExtParams denseKScaleCopy{1, kScalesPerRow, 0, 0, 0};
    const uint32_t startSlot = row - slotOrigin;
    for (uint32_t i = 0; i < rows; ++i) {
      const uint64_t slot = static_cast<uint64_t>(slots.GetValue(startSlot + i));
      if (slot >= cacheLayout_.slot_capacity) {
        continue;
      }
      const uint64_t base = (slot >> shift) * cacheLayout_.page_stride_bytes;
      const uint32_t offset = slot & mask;
      if constexpr (Kind == CacheLayout::PA_NZ) {
        DataCopy(outputGm_[base + offset * kDmaBytes], packed[i * kPackedWidth], payloadCopy);
      } else {
        DataCopy(outputGm_[base + offset * kPackedWidth], packed[i * kPackedWidth], kPackedWidth);
      }

      if constexpr (WriteVScale) {
        if (ShouldWriteVScale(slot >> kVScaleGroupShift)) {
          const uint32_t group = offset >> kVScaleGroupShift;
          if constexpr (Kind == CacheLayout::PA_NZ) {
            DataCopy(scalesGm_[base + group * kDmaBytes], scales, vScaleCopy);
          } else {
            DataCopy(scalesGm_[base + group * scaleBytes], scales, scaleBytes);
          }
        }
      } else if constexpr (!StaticV && Kind == CacheLayout::PA_NZ) {
        const uint32_t within = offset % kKScaleSegment;
        const uint64_t dst = base + (offset - within) * kScalesPerRow + within * kScalePairBytes;
        DataCopyPad(scalesGm_[dst], scales[i * kScaleBankBytes], kScaleCopy);
      } else if constexpr (!StaticV) {
        DataCopyPad(scalesGm_[base + offset * kScalesPerRow], scales[i * kPaddedScaleBytes], denseKScaleCopy);
      }
    }
  }

  template <typename Slot>
  __aicore__ inline void WriteSparseMultiHead(const LocalTensor<int8_t>& packed, const LocalTensor<uint8_t>& scales,
                                              uint32_t row, uint32_t rows, uint32_t slotOrigin) {
    const auto slots = slots_.ReinterpretCast<Slot>();
    const uint32_t heads = kvHeads_;
    const uint32_t mask = cacheLayout_.page_tokens_mask;
    const uint32_t shift = cacheLayout_.page_tokens_shift;
    const uint32_t block = mask + 1;
    constexpr uint32_t fragments = kPackedWidth / kDmaBytes;
    constexpr uint32_t scaleBytes = kWidth * kScalePairBytes;
    const uint32_t groupsPerBlock = block / kVScaleGroupTokens;
    const DataCopyExtParams kScaleCopy{kScalePairs, kScalePairBytes, 0, (kKScaleSegment - 1) * kScalePairBytes, 0};
    uint32_t slotIndex = row / heads - slotOrigin;
    uint32_t firstHead = row % heads;
    for (uint32_t i = 0; i < rows; ++slotIndex) {
      const uint32_t headCount = rows - i < heads - firstHead ? rows - i : heads - firstHead;
      const uint64_t slot = static_cast<uint64_t>(slots.GetValue(slotIndex));
      if (slot < cacheLayout_.slot_capacity) {
        const uint64_t base = (slot >> shift) * cacheLayout_.page_stride_bytes;
        const uint32_t offset = slot & mask;
        if constexpr (Kind == CacheLayout::PA_NZ) {
          const uint64_t payload = base + (firstHead * fragments * block + offset) * kDmaBytes;
          const DataCopyParams copy{static_cast<uint16_t>(headCount * fragments), 1, 0, static_cast<uint16_t>(mask)};
          DataCopy(outputGm_[payload], packed[i * kPackedWidth], copy);
        } else {
          WriteDensePayload(outputGm_, packed, base, offset, block, heads, firstHead, headCount, i, 1);
        }

        if constexpr (WriteVScale) {
          // A partial token only covers its live heads. Mark the group only
          // after a full token so another part of the tile cannot omit a head.
          if (headCount != heads || ShouldWriteVScale(slot >> kVScaleGroupShift)) {
            const uint32_t group = offset >> kVScaleGroupShift;
            if constexpr (Kind == CacheLayout::PA_NZ) {
              const uint64_t dst = base + firstHead * groupsPerBlock * scaleBytes + group * kDmaBytes;
              const DataCopyParams copy{static_cast<uint16_t>(headCount * scaleBytes / kDmaBytes), 1, 0,
                                        static_cast<uint16_t>(groupsPerBlock - 1)};
              DataCopy(scalesGm_[dst], scales[firstHead * scaleBytes], copy);
            } else if constexpr (Kind == CacheLayout::PA_BBND) {
              const uint64_t dst = base + (group * heads + firstHead) * scaleBytes;
              DataCopy(scalesGm_[dst], scales[firstHead * scaleBytes], headCount * scaleBytes);
            } else {
              const uint64_t dst = base + (firstHead * groupsPerBlock + group) * scaleBytes;
              const DataCopyParams copy{static_cast<uint16_t>(headCount), scaleBytes / kDmaBytes, 0,
                                        static_cast<uint16_t>((groupsPerBlock - 1) * scaleBytes / kDmaBytes)};
              DataCopy(scalesGm_[dst], scales[firstHead * scaleBytes], copy);
            }
          }
        } else if constexpr (!StaticV && Kind == CacheLayout::PA_NZ) {
          const uint32_t within = offset % kKScaleSegment;
          const uint64_t dst = base + (firstHead * block + offset - within) * kScalesPerRow + within * kScalePairBytes;
          for (uint32_t head = 0; head < headCount; ++head) {
            DataCopyPad(scalesGm_[dst + head * block * kScalesPerRow], scales[(i + head) * kScaleBankBytes], kScaleCopy);
          }
        } else if constexpr (!StaticV) {
          WriteDenseKScale(scalesGm_, scales, base, offset, block, heads, firstHead, headCount, i, 1);
        }
      }
      i += headCount;
      firstHead = 0;
    }
  }

  GlobalTensor<int8_t> outputGm_;
  GlobalTensor<bfloat16_t> unrotatedInputGm_;
  GlobalTensor<uint8_t> scalesGm_;
  GlobalTensor<int32_t> slots32Gm_;
  GlobalTensor<int64_t> slots64Gm_;
  LocalTensor<bfloat16_t> input_, reciprocal_;
  LocalTensor<int8_t> packed_[kOutputSlots];
  LocalTensor<uint8_t> scales_[kOutputSlots], duplicatedScales_;
  LocalTensor<int64_t> slots_;
  CubeCacheLayout cacheLayout_;
  bool shortRuns_;
  uint64_t firstScaleGroup_;
  uint64_t writtenScaleGroups_[kScaleWindowWords];
  uint32_t rows_, first_, last_, kvHeads_, qHeads_, tokens_, subBlock_;
};

}  // namespace vllm_ascend::mxfp4
