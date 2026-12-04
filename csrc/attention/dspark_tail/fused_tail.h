// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" void launch_fused_add_argmax_store_embed(
    void* stream,
    uint32_t blocks,
    uint8_t* baseLogits,
    uint8_t* corrLogits,
    uint8_t* wsVal,
    uint8_t* wsIdx,
    uint8_t* outIds,
    uint8_t* embTable,
    uint8_t* outEmb,
    uint64_t baseRowStride,
    uint32_t B,
    uint32_t V,
    int64_t outOffset,
    int64_t outStride,
    uint32_t embDim);
