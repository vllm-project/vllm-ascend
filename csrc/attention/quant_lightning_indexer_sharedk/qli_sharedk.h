// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" {

int launch_qli_sharedk_c8_fp32(
    uint32_t blockDim,
    void* stream,
    void* query,
    void* key,
    void* weights,
    void* queryScale,
    void* keyScale,
    void* cuSeqlensQ,
    void* sequsedK,
    void* blockTable,
    void* sparseIndices,
    void* sparseValues,
    void* workspace,
    uint32_t bSize,
    uint32_t totalQ,
    uint32_t maxBlocksPerReq,
    uint32_t topk,
    uint32_t s1Base,
    uint32_t useS2Block256,
    uint32_t returnValue,
    uint32_t keyStride0,
    uint32_t keyScaleStride0);

int launch_qli_sharedk_c4_mxfp4(
    uint32_t blockDim,
    void* stream,
    void* query,
    void* key,
    void* weights,
    void* queryScale,
    void* keyScale,
    void* cuSeqlensQ,
    void* sequsedK,
    void* blockTable,
    void* sparseIndices,
    void* sparseValues,
    void* workspace,
    uint32_t bSize,
    uint32_t totalQ,
    uint32_t maxBlocksPerReq,
    uint32_t topk,
    uint32_t s1Base,
    uint32_t useS2Block256,
    uint32_t returnValue,
    uint32_t keyStride0,
    uint32_t keyScaleStride0);

}  // extern "C"
