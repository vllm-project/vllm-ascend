// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace vllm_ascend::selected_kv {

// Each physical AIV owns one fixed-stride partial bitmap and one [count, error, ...] row.
// All requests reuse this layout, including on streams with fewer AIVs.
constexpr uint32_t kUnionCores = 48U;
constexpr uint32_t kFallbackUnionCores = 32U;
constexpr uint32_t kBitmapWordBits = 32U;
constexpr uint32_t kBitmapWordShift = 5U;
constexpr uint32_t kHistoryIdsPerCoreTile = 2048U;
constexpr uint32_t kCounterStride = 8U;
constexpr uint32_t kMaxHistoryTokens = 1048576U;
constexpr uint32_t kMaxRequests = 256U;
constexpr uint32_t kMaxBatchedTokens = 65536U;
constexpr uint32_t kMaxTopkWidth = 16384U;
constexpr uint32_t kMaxPageRows = 4096U;
constexpr uint32_t kMaxCopyBytes = 32768U;
constexpr uint32_t kMaxTableColumns = 16384U;  // Only the history prefix is buffered in UB.
constexpr uint32_t kUnionCapacityAlignment = 128U;

static_assert((1U << kBitmapWordShift) == kBitmapWordBits, "Bitmap word shift must match 32-bit uint32_t words");
static_assert(kHistoryIdsPerCoreTile > 0U && kHistoryIdsPerCoreTile % kBitmapWordBits == 0U,
              "History IDs per core tile must align to 32-bit bitmap words");

constexpr uint32_t kBitmapWordsPerCoreTile = kHistoryIdsPerCoreTile / kBitmapWordBits;
constexpr uint32_t kUnionTileIds = kUnionCores * kHistoryIdsPerCoreTile;
constexpr uint32_t kMaxUnionBitmapWords =
    ((kMaxHistoryTokens + kUnionTileIds - 1U) / kUnionTileIds) * kUnionCores * kBitmapWordsPerCoreTile;
constexpr uint32_t kMaxPartialBitmapWords = kUnionCores * kMaxUnionBitmapWords;
constexpr uint32_t kUnionScratchStatusWords = kUnionCores * kCounterStride;

// At 48 AIVs the last tile pads the 1M history to 33,792 words. Every fallback
// width divides 32 and therefore needs no padding at the maximum history.
static_assert(kMaxUnionBitmapWords * kBitmapWordBits >= kMaxHistoryTokens, "Union bitmap must cover the full history");
static_assert(kFallbackUnionCores <= kUnionCores && (kFallbackUnionCores & (kFallbackUnionCores - 1U)) == 0U &&
                  kMaxHistoryTokens % (kFallbackUnionCores * kHistoryIdsPerCoreTile) == 0U,
              "All power-of-two fallbacks must fit the same bitmap stride");

}  // namespace vllm_ascend::selected_kv
