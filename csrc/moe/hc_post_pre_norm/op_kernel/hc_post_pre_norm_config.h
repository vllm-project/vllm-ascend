/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef VLLM_ASCEND_HC_POST_PRE_NORM_CONFIG_H
#define VLLM_ASCEND_HC_POST_PRE_NORM_CONFIG_H

#include <cstddef>
#include <cstdint>

namespace HcPostPreNorm {
constexpr int64_t kHcMult = 4;
constexpr int64_t kHiddenSize = 5120;

constexpr std::size_t kFp32OutputIndex = 5;
constexpr std::size_t kReturnFp32AttrIndex = 5;
constexpr uint64_t kWithFp32TilingKey = 2;
constexpr uint64_t kWithoutFp32TilingKey = 3;
constexpr uint64_t kMpmdWithFp32TilingKey = 4;
constexpr uint64_t kMpmdWithoutFp32TilingKey = 5;
constexpr uint64_t kRowWithFp32TilingKey = 6;
constexpr uint64_t kRowWithoutFp32TilingKey = 7;
constexpr uint64_t kSmallRowWithFp32TilingKey = 8;
constexpr uint64_t kSmallRowWithoutFp32TilingKey = 9;

constexpr uint32_t kTileElements = 1024;
constexpr uint32_t kTilesPerRow = kHiddenSize / kTileElements;
constexpr uint32_t kBankOffset = 256;

// Keep the host UB budget in sync with the row producer's queue depths and scratch buffers.
constexpr uint32_t kBf16RowBytes = kHiddenSize * sizeof(uint16_t);
constexpr uint32_t kFp32RowBytes = kHiddenSize * sizeof(float);
constexpr uint32_t kResidualTileBytes = kHcMult * kTileElements * sizeof(uint16_t);
constexpr uint32_t kProductsBytes = kHcMult * kTileElements * sizeof(float) + kBankOffset;
constexpr uint32_t kWeightsBytes = (kHcMult + 2) * 32;
constexpr uint32_t kBroadcastBytes = (kHcMult + 2) * 256;
// Double-buffer input, residual, weights and BF16 output. FP32 output slots are optional.
constexpr uint32_t kRowUbBytes = 2 * (2 * kBf16RowBytes + kResidualTileBytes + kWeightsBytes) +
                                 3 * kFp32RowBytes + kProductsBytes + kBroadcastBytes;
}  // namespace HcPostPreNorm

#endif
