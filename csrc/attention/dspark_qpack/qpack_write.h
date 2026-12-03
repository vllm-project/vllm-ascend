// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" void launch_dspark_pre_quant_pack_write(
    void* stream,
    uint32_t blocks,
    uint8_t* qNopePtr,
    uint8_t* qRopePtr,
    uint8_t* nopeStgPtr,
    uint8_t* ropeStgPtr,
    uint8_t* slotsPtr,
    uint8_t* packedQPtr,
    uint8_t* qDescalePtr,
    uint8_t* kvCachePtr,
    uint64_t cachePageStride,
    uint32_t numTokens,
    uint32_t prologHeads,
    uint32_t numHeads,
    uint32_t numPages,
    uint32_t wideSlots,
    uint32_t fp8NzMode,
    float invFakDescale,
    float latentScale,
    float ropeScale);
