// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "../mxfp4_fwht_qkv_cube_cache_tiling_data.h"
#include "kernel_operator.h"

namespace vllm_ascend::mxfp4 {
using namespace AscendC;

constexpr uint32_t kVectorSubBlocks = 2;
constexpr uint32_t kSlots = 2;
constexpr uint32_t kInnerTile = 64;
constexpr uint32_t kFractal = 16;
constexpr uint32_t kWidth = HEAD_SIZE;
constexpr uint32_t kPackedWidth = kWidth / 2;
constexpr uint32_t kGroupSize = SCALE_GROUP_SIZE;
constexpr uint32_t kScalesPerRow = kWidth / kGroupSize;
constexpr uint32_t kPaddedScaleBytes = CACHE_DMA_BYTES;
constexpr uint32_t kScalePairBytes = 2;
constexpr uint32_t kScalePairs = kScalesPerRow / kScalePairBytes;
constexpr uint32_t kScaleBankBytes = kScalePairs * kPaddedScaleBytes;
constexpr uint32_t kFlagReady = 0;
constexpr uint32_t kFlagFree = kFlagReady + kSlots;
constexpr uint32_t kAiv1FlagOffset = 16;
constexpr uint32_t kCrossCoreMode = 4;

template <uint32_t Rows>
struct TileLayout {
  static constexpr uint32_t halfRows = Rows / kVectorSubBlocks;
  static constexpr uint32_t accumSlots = Rows == TINY_TILE_ROWS ? 1 : kSlots;
  static constexpr uint32_t inputElements = halfRows * kWidth;
  static constexpr uint32_t inputBytes = inputElements * sizeof(bfloat16_t);
  static constexpr uint32_t packedOffset = kSlots * inputBytes;
};

}  // namespace vllm_ascend::mxfp4
