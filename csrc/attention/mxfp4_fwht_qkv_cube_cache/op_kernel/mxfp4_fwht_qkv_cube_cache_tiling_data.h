// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include <cstdint>
#include <limits>

namespace vllm_ascend::mxfp4 {
inline constexpr uint32_t HEAD_SIZE = 256;
inline constexpr uint32_t SCALE_GROUP_SIZE = 32;
inline constexpr uint32_t TINY_TILE_ROWS = 32;
inline constexpr uint32_t SMALL_TILE_ROWS = 64;
inline constexpr uint32_t MEDIUM_TILE_ROWS = 128;
inline constexpr uint32_t MIN_CACHE_PAGE_TOKENS = 128;
inline constexpr uint32_t MAX_CACHE_PAGE_TOKENS = 1024;
inline constexpr int64_t CACHE_DMA_BYTES = 32;
inline constexpr uint32_t PAGE_SHIFT_MASK = 0xF;
inline constexpr uint32_t SLOTS_INT32_FLAG = 1U << 4;
inline constexpr uint32_t N2TGD_FLAG = 1U << 5;
inline constexpr uint32_t V_ROTATION_FLAG = 1U << 6;
inline constexpr uint32_t CORE_COUNT_BITS = 10;
inline constexpr uint32_t CORE_COUNT_MASK = (1U << CORE_COUNT_BITS) - 1;

enum class CacheLayout : uint8_t { PA_NZ, PA_BBND, PA_BNBD };
// KV reciprocals occupy at most 32 KiB of the vector UB alongside two rotation
// tiles.
inline constexpr uint32_t MAX_CUBE_KV_HEADS = 64;

// The four PA_NZ views use separate base addresses within the same page pitch.
// Keep the launch arguments read-only across cores and graph replays.
struct CubeCacheLayout {
  uint64_t page_stride_bytes;
  uint64_t slot_capacity;
  bool slots_int32;
  bool query_scales_n2tgd;
  uint8_t page_tokens_shift;
  uint16_t page_tokens_mask;
};

struct CubeCoreSplit {
  uint32_t q_blocks = 0;
  uint32_t k_blocks = 0;
  uint32_t v_blocks = 0;
};

constexpr bool valid_cache_geometry(int64_t layout, int64_t page_tokens, int64_t pages, int64_t pitch,
                                    int64_t kv_heads) {
  if (layout < static_cast<int64_t>(CacheLayout::PA_NZ) || layout > static_cast<int64_t>(CacheLayout::PA_BNBD) ||
      page_tokens < MIN_CACHE_PAGE_TOKENS || page_tokens > MAX_CACHE_PAGE_TOKENS ||
      (page_tokens & (page_tokens - 1)) != 0 || pages < 1 || pitch < CACHE_DMA_BYTES || pitch % CACHE_DMA_BYTES != 0 ||
      kv_heads == 0 || kv_heads > MAX_CUBE_KV_HEADS) {
    return false;
  }
  // GE infers unknown head counts before tiling receives the concrete descriptors.
  const int64_t bytes = page_tokens * (kv_heads > 0 ? kv_heads : 1) * (HEAD_SIZE / 2);
  return pitch >= bytes && pages - 1 <= (std::numeric_limits<int64_t>::max() - bytes) / pitch;
}

constexpr int64_t cache_span(int64_t pages, int64_t pitch, int64_t page_tokens, int64_t kv_heads,
                             int64_t bytes_per_head_token) {
  return kv_heads < 0 ? -1 : (pages - 1) * pitch + page_tokens * kv_heads * bytes_per_head_token;
}

// Both views have the same pitch and one contiguous payload per page.
// With their bases sorted, only the two nearest pages can overlap.
constexpr bool cache_pages_overlap(uint64_t distance, uint64_t pages, uint64_t pitch, uint64_t first_bytes,
                                   uint64_t second_bytes) {
  const auto page = distance / pitch;
  const auto offset = distance % pitch;
  return page < pages && (offset < first_bytes || (page + 1 < pages && second_bytes > pitch - offset));
}
}  // namespace vllm_ascend::mxfp4

// Device layout mirroring the fields registered under op_host.
struct Mxfp4FwhtQkvCubeCacheTilingData {
  uint64_t page_stride_bytes;
  uint64_t slot_capacity;
  uint32_t tokens;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t core_split;
  uint32_t sparse_core_split;
  uint32_t flags;
};
