// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace kda_packed_conv {

constexpr int32_t kHeads = 96;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kChannels = 3 * kHeads * kHeadDim;
constexpr int32_t kTileWidth = 768;
constexpr int32_t kMaxVectorCores = 64;
constexpr uint32_t kQslI64 = 1u << 0;
constexpr uint32_t kIndexI64 = 1u << 1;
constexpr uint32_t kAcceptedI64 = 1u << 2;

}  // namespace kda_packed_conv

extern "C" int launch_causal_conv1d_update_packed_qkv_beta(
    void* stream,
    uint32_t blockDim,
    void* received,
    void* convState,
    void* weight,
    void* queryStartLoc,
    void* convStateIndices,
    void* numAcceptedTokens,
    void* y,
    void* betaOut,
    int32_t batch,
    int32_t capacity,
    int32_t stateSlots,
    int32_t numStateBlocks,
    int64_t cacheIndexStride,
    int64_t stateStride0,
    int64_t stateStride1,
    int32_t hintLen,
    int32_t tpSize,
    uint32_t flags);
