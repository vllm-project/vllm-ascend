// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace kda_packed_conv {

constexpr int32_t kHeads = 96;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kChannels = 3 * kHeads * kHeadDim;
constexpr int32_t kTileWidth = 768;
constexpr uint32_t kQslI64 = 1u << 0;
constexpr uint32_t kIndexI64 = 1u << 1;
constexpr uint32_t kAcceptedI64 = 1u << 2;

struct PackedConv1dTilingData {
    int64_t cacheIndexStride;
    int64_t stateStride0;
    int64_t stateStride1;
    int32_t batch;
    int32_t capacity;
    int32_t stateSlots;
    int32_t numStateBlocks;
    uint32_t flags;
    uint32_t reserved;
};

}  // namespace kda_packed_conv

#define TILING_KEY_TP8_Q4 1UL
#define TILING_KEY_TP8_Q8 2UL
#define TILING_KEY_TP16_Q4 3UL
#define TILING_KEY_TP16_Q8 4UL
