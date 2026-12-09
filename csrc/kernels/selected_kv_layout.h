// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace vllm_ascend::selected_kv {

// Coupled 3-stage AIV union-bitmap layout shared across the AscendC kernels,
// the PyTorch C++ operator wrapper, and Python workspace budgeting.
constexpr uint32_t kUnionCores = 32U;
constexpr uint32_t kBitmapWordBits = 32U;
constexpr uint32_t kBitmapWordShift = 5U;
constexpr uint32_t kHistoryIdsPerCoreTile = 2048U;
constexpr uint32_t kCounterStride = 8U;
constexpr uint32_t kUnionStatusStages = 2U;  // [partErr, groupStats], each kUnionCores * kCounterStride int32 words
constexpr uint32_t kMaxHistoryTokens = 1048576U;

static_assert((1U << kBitmapWordShift) == kBitmapWordBits, "Bitmap word shift must match 32-bit uint32_t words");
static_assert(kUnionCores > 0U && (kUnionCores & (kUnionCores - 1U)) == 0U,
              "Tree OR reduction in selected_kv_reduce_bitmap_kernel requires power-of-two kUnionCores");
static_assert(kHistoryIdsPerCoreTile > 0U && kHistoryIdsPerCoreTile % kBitmapWordBits == 0U,
              "History IDs per core tile must align to 32-bit bitmap words");

constexpr uint32_t kBitmapWordsPerCoreTile = kHistoryIdsPerCoreTile / kBitmapWordBits;
constexpr uint32_t kHistoryIdsPerGroup = kUnionCores * kHistoryIdsPerCoreTile;

constexpr uint32_t UnionGroupsForHistory(uint32_t history_tokens) {
  const uint32_t groups = (history_tokens + kHistoryIdsPerGroup - 1U) / kHistoryIdsPerGroup;
  return groups == 0U ? 1U : groups;
}

constexpr uint32_t UnionWordsPerCore(uint32_t history_tokens) {
  return UnionGroupsForHistory(history_tokens) * kBitmapWordsPerCoreTile;
}

constexpr uint32_t kMaxUnionWordsPerCore = UnionWordsPerCore(kMaxHistoryTokens);
constexpr uint32_t kMaxUnionBitmapWords = kUnionCores * kMaxUnionWordsPerCore;
constexpr uint32_t kMaxPartialBitmapWords = kUnionCores * kMaxUnionBitmapWords;
constexpr uint32_t kUnionScratchStatusWords = kUnionStatusStages * kUnionCores * kCounterStride;

static_assert(static_cast<uint64_t>(kMaxUnionBitmapWords) * kBitmapWordBits >= kMaxHistoryTokens,
              "Union bitmap backing words must cover kMaxHistoryTokens");

}  // namespace vllm_ascend::selected_kv
