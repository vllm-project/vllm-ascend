// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int launch_fused_transpose_gated_rmsnorm(void* stream, uint32_t blockDim, void* x, void* receivedGate,
                                                    void* weight, void* sendBuf, int32_t tpSize, int32_t capacity,
                                                    int32_t numActualTokens, int32_t rankHeads, int32_t chunksPerRank,
                                                    int32_t tokPerChunk, float eps, int32_t isSilu,
                                                    int32_t weightIsFp32, int32_t gateStride);

extern "C" int launch_fused_transpose_gated_rmsnorm_legacy_bs12(
    void* stream, uint32_t blockDim, void* x, void* receivedGate, void* weight, void* sendBuf, int32_t tpSize,
    int32_t capacity, int32_t numActualTokens, int32_t rankHeads, int32_t chunksPerRank, int32_t tokPerChunk, float eps,
    int32_t isSilu, int32_t weightIsFp32);
