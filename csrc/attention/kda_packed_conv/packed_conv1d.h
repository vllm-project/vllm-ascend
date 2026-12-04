// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" {

int launch_causal_conv1d_update_packed_qkv_beta(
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
    int32_t tpSize,
    int32_t capacity,
    int32_t rankHeads,
    int32_t rankWidth,
    int32_t packedStride,
    int32_t dim,
    int32_t stateSlots,
    int64_t stateStride0,
    int64_t stateStride1,
    int32_t subTileDim,
    int32_t subTilesPerSeq,
    int32_t hintLen,
    uint32_t flags,
    int32_t nullBlockId);

int launch_fast_concat_qkv_beta(
    void* stream,
    uint32_t blockDim,
    void* qkv,
    void* beta,
    void* packed,
    int32_t numRows,
    int32_t qkvWidth,
    int32_t betaWidth);

}  // extern "C"
