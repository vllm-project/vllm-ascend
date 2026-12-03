// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" void launch_kv_rmsnorm_rope_cache_write(
    void* stream,
    uint32_t blocks,
    uint8_t* kvRawPtr,
    uint8_t* gammaPtr,
    uint8_t* cosPtr,
    uint8_t* sinPtr,
    uint8_t* slotsPtr,
    uint8_t* cache0,
    uint8_t* cache1,
    uint8_t* cache2,
    uint8_t* cache3,
    uint8_t* cache4,
    uint64_t cachePageStride,
    uint32_t numLayers,
    uint32_t numTokens,
    uint32_t numPages,
    uint32_t wideSlots,
    uint32_t fp8NzMode,
    uint32_t interleavedRope,
    float eps,
    float latentScale,
    float ropeScale);
