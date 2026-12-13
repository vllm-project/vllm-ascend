// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "mxfp4_fwht_qkv_cube_cache_common_arch35.h"

namespace vllm_ascend::mxfp4 {

constexpr FixpipeConfig kFixToUb{CO2Layout::ROW_MAJOR, true};

template <uint32_t Rows>
class CubeRotationKernel {
 public:
  __aicore__ inline void Init(GM_ADDR input, uint32_t rows, uint32_t first, uint32_t last) {
    rows_ = rows;
    first_ = first;
    last_ = last;
    inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    InitBuffer();
  }

  __aicore__ static inline void PrefetchRotation(GM_ADDR rotation) {
    constexpr uint32_t columns = Rows == TINY_TILE_ROWS ? rotationSliceColumns : kWidth;
    CopyRotationRange(rotation, 0, columns);
  }

  __aicore__ inline void Process(GM_ADDR rotation) {
    InitEvents();
    CopyIn(first_, 0);
    if constexpr (Rows == TINY_TILE_ROWS) {
      // The first input event follows both X and the first slice of B.
      // Later slices can arrive while MTE1 and Cube consume earlier slices.
#pragma unroll
      for (uint32_t slice = 1; slice < kWidth / rotationSliceColumns; ++slice) {
        CopyRotationRange(rotation, slice * rotationSliceColumns, rotationSliceColumns);
        SetFlag<HardEvent::MTE2_MTE1>(slice);
      }
    }
    for (uint32_t tile = first_; tile < last_; ++tile) {
      const uint32_t slot = (tile - first_) % kSlots;
      if constexpr (Rows != TINY_TILE_ROWS) {
        if (tile + 1 < last_) {
          const uint32_t nextSlot = (slot + 1) % kSlots;
          if (tile != first_) {
            WaitFlag<HardEvent::MTE1_MTE2>(nextSlot);
          }
          CopyIn(tile + 1, nextSlot);
        }
      }

      WaitFlag<HardEvent::MTE2_MTE1>(slot);
      const uint32_t accumSlot = (tile - first_) % Layout::accumSlots;
      auto accum = cL0_[accumSlot * cL0Elements];
      Compute(aL1_[slot], accum, accumSlot);
      if constexpr (Rows != TINY_TILE_ROWS) {
        // Signal only when this bank will be filled again.
        if (tile + kSlots < last_) {
          SetFlag<HardEvent::MTE1_MTE2>(slot);
        }
      }
      CopyOut(accum, slot, accumSlot);
    }
    DrainPipeline();
  }

 private:
  __aicore__ static inline void CopyNdToL1(const LocalTensor<bfloat16_t>& dst, const GlobalTensor<bfloat16_t>& src,
                                           uint32_t rows, uint32_t rowsAligned, uint32_t columns = kWidth) {
    Nd2NzParams params{};
    params.ndNum = 1;
    params.nValue = rows;
    params.dValue = columns;
    params.srcDValue = kWidth;
    params.dstNzC0Stride = rowsAligned;
    params.dstNzNStride = 1;
    DataCopy(dst, src, params);
  }

  __aicore__ static inline void CopyRotationRange(GM_ADDR rotation, uint32_t firstColumn, uint32_t columns) {
    GlobalTensor<bfloat16_t> matrix;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rotation));
    const uint32_t offset = rotationL1Offset + firstColumn * kWidth * sizeof(bfloat16_t);
    const LocalTensor<bfloat16_t> destination(TPosition::B1, offset, columns * kWidth);
    CopyNdToL1(destination, matrix[firstColumn], kWidth, kWidth, columns);
  }

  __aicore__ static inline void LoadOperand(const LocalTensor<bfloat16_t>& dst, const LocalTensor<bfloat16_t>& src,
                                            uint32_t rows, uint32_t kStart) {
    LoadData2DParamsV2 params{};
    params.mStep = rows / kFractal;
    params.kStep = kInnerTile / kFractal;
    params.srcStride = params.mStep;
    params.dstStride = params.mStep;
    LoadData(dst, src[kStart * rows], params);
  }

  using Layout = TileLayout<Rows>;
  static constexpr uint32_t aL1Elements = Rows * kWidth;
  static constexpr uint32_t bL1Elements = kWidth * kWidth;
  static constexpr uint32_t rotationSliceColumns = 2 * kInnerTile;
  static constexpr uint32_t rotationL1Offset = aL1Elements * sizeof(bfloat16_t);
  static constexpr uint32_t secondInputL1Offset = rotationL1Offset + bL1Elements * sizeof(bfloat16_t);
  static_assert(secondInputL1Offset + aL1Elements * sizeof(bfloat16_t) <= TOTAL_L1_SIZE);
  static constexpr uint32_t aL0Elements = Rows * kInnerTile;
  static constexpr uint32_t bL0Elements = kWidth * kInnerTile;
  static constexpr uint32_t cL0Elements = Rows * kWidth;

  __aicore__ inline void InitBuffer() {
    // Keep the first input bank and the resident rotation at their original addresses.
    aL1_[0] = LocalTensor<bfloat16_t>(TPosition::A1, 0, aL1Elements);
    aL1_[1] = LocalTensor<bfloat16_t>(TPosition::A1, secondInputL1Offset, aL1Elements);
    bL1_ = LocalTensor<bfloat16_t>(TPosition::B1, rotationL1Offset, bL1Elements);
    aL0_ = LocalTensor<bfloat16_t>(TPosition::A2, 0, kSlots * aL0Elements);
    bL0_ = LocalTensor<bfloat16_t>(TPosition::B2, 0, kSlots * bL0Elements);
    cL0_ = LocalTensor<float>(TPosition::CO1, 0, Layout::accumSlots * cL0Elements);
  }

  __aicore__ inline void InitEvents() {
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      SetFlag<HardEvent::M_MTE1>(slot);
    }
    for (uint32_t slot = 0; slot < Layout::accumSlots; ++slot) {
      SetFlag<HardEvent::FIX_M>(slot);
    }
  }

  __aicore__ inline void CopyIn(uint32_t tile, uint32_t slot) {
    const uint64_t row = static_cast<uint64_t>(tile) * Rows;
    const uint32_t actualRows = rows_ - row < Rows ? rows_ - row : Rows;
    CopyNdToL1(aL1_[slot], inputGm_[row * kWidth], actualRows, Rows);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
  }

  __aicore__ inline void Compute(const LocalTensor<bfloat16_t>& input, const LocalTensor<float>& accum,
                                uint32_t accumSlot) {
    WaitFlag<HardEvent::FIX_M>(accumSlot);
    for (uint32_t kStart = 0; kStart < kWidth; kStart += kInnerTile) {
      const uint32_t operandSlot = (kStart / kInnerTile) % kSlots;
      auto left = aL0_[operandSlot * aL0Elements];
      auto right = bL0_[operandSlot * bL0Elements];
      WaitFlag<HardEvent::M_MTE1>(operandSlot);
      if constexpr (Rows == TINY_TILE_ROWS) {
        if (kStart == rotationSliceColumns) {
          WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }
      }
      LoadOperand(left, input, Rows, kStart);
      LoadOperand(right, bL1_, kWidth, kStart);
      SetFlag<HardEvent::MTE1_M>(operandSlot);
      WaitFlag<HardEvent::MTE1_M>(operandSlot);
      MmadParams params{};
      params.m = Rows;
      params.n = kWidth;
      params.k = kInnerTile;
      params.cmatrixInitVal = kStart == 0;
      Mmad(accum, left, right, params);
      SetFlag<HardEvent::M_MTE1>(operandSlot);
    }
  }

  __aicore__ inline void CopyOut(const LocalTensor<float>& accum, uint32_t slot, uint32_t accumSlot) {
    SetFlag<HardEvent::M_FIX>(accumSlot);
    WaitFlag<HardEvent::M_FIX>(accumSlot);
    // Both AIVs must release a slot before Fixpipe overwrites either half.
    CrossCoreWaitFlag<kCrossCoreMode, PIPE_FIX>(kFlagFree + slot);
    CrossCoreWaitFlag<kCrossCoreMode, PIPE_FIX>(kFlagFree + slot + kAiv1FlagOffset);
    LocalTensor<bfloat16_t> dst(TPosition::VECIN, slot * Layout::inputBytes, Layout::inputElements);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> params{};
    params.nSize = kWidth;
    params.mSize = Layout::halfRows;
    params.srcStride = Rows;
    params.dstStride = kWidth;
    params.quantPre = QuantMode_t::F322BF16;
    params.params.ndNum = 1;
    // On 3510 the BF16 conversion and the dual-destination mode cannot be
    // used together. Publish each half to its own AIV UB with conversion.
    params.subBlockId = 0;
    Fixpipe<bfloat16_t, float, kFixToUb>(dst, accum, params);
    CrossCoreSetFlag<kCrossCoreMode, PIPE_FIX>(kFlagReady + slot);
    params.subBlockId = 1;
    Fixpipe<bfloat16_t, float, kFixToUb>(dst, accum[Layout::halfRows * kFractal], params);
    CrossCoreSetFlag<kCrossCoreMode, PIPE_FIX>(kFlagReady + slot + kAiv1FlagOffset);
    SetFlag<HardEvent::FIX_M>(accumSlot);
  }

  __aicore__ inline void DrainPipeline() {
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      WaitFlag<HardEvent::M_MTE1>(slot);
      if (Rows != TINY_TILE_ROWS || slot == 0) {
        CrossCoreWaitFlag<kCrossCoreMode, PIPE_FIX>(kFlagFree + slot);
        CrossCoreWaitFlag<kCrossCoreMode, PIPE_FIX>(kFlagFree + slot + kAiv1FlagOffset);
      }
    }
    for (uint32_t slot = 0; slot < Layout::accumSlots; ++slot) {
      WaitFlag<HardEvent::FIX_M>(slot);
    }
  }

  GlobalTensor<bfloat16_t> inputGm_;
  LocalTensor<bfloat16_t> aL1_[kSlots], bL1_, aL0_, bL0_;
  LocalTensor<float> cL0_;
  uint32_t rows_, first_, last_;
};

}  // namespace vllm_ascend::mxfp4
