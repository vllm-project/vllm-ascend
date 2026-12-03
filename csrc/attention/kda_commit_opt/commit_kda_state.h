// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" {

int launch_commit_kda_state_ascendc(
    void* stateBaseAddrs,
    void* stateBlockStrides,
    void* corrBaseAddrs,
    void* corrBlockStrides,
    void* kgBaseAddrs,
    void* kgBlockStrides,
    void* decayBaseAddrs,
    void* normKeyBaseAddrs,
    void* aLog,
    void* dtBias,
    void* stateIndices,
    void* commitLens,
    void* finalStateIndices,
    void* boundaryStateIndices,
    void* boundaryRecoveryLens,
    int32_t batch,
    int32_t numLayers,
    int32_t numHeads,
    int32_t specQueryLen,
    int32_t nullBlockId,
    int64_t strideStateHead,
    int64_t strideCorrHead,
    int64_t strideCorrPos,
    int64_t strideKgHead,
    int64_t strideKgPos,
    int64_t strideStateIndices,
    float lowerBound,
    int32_t alignMode,
    uint32_t flags,
    void* streamPtr);

int launch_compact_conv_state_ascendc(
    void* convStateBaseAddrs,
    void* convStateBlockStrides,
    void* convStateDimStrides,
    void* convStateTokenStrides,
    void* stateIndices,
    void* commitLens,
    void* finalStateIndices,
    void* boundaryStateIndices,
    void* boundaryRecoveryLens,
    int32_t batch,
    int32_t numLayers,
    int32_t convDim,
    int32_t convHistoryLen,
    int32_t nullBlockId,
    int64_t strideStateIndices,
    uint32_t flags,
    void* streamPtr);

}  // extern "C"
