// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int launch_causal_conv1d_update_bf16(
    void* stream,
    uint32_t blockDim,
    void* x,
    void* convState,
    void* weight,
    void* bias,
    void* queryStartLoc,
    void* convStateIndices,
    void* numAcceptedTokens,
    void* y,
    int32_t batch,
    int32_t dim,
    int32_t seqLen,
    int32_t stateSlots,
    int64_t stateStride0,
    int64_t stateStride1,
    int32_t tilesPerSeq,
    int32_t tileDim,
    int32_t subTileDim,
    uint32_t flags,
    int64_t nullBlockId,
    int64_t padSlotId);
