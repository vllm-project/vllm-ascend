// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" {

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
