// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace qkv_beta_concat {

constexpr int32_t kRowsPerBatch = 8;
constexpr int32_t kUbAlignElements = 16;
constexpr uint32_t kUbBytes = 128U * 1024U;

}  // namespace qkv_beta_concat

extern "C" {

int launch_fast_concat_qkv_beta(void* stream, uint32_t blockDim, void* qkv, void* beta, void* packed, int32_t numRows,
                                int32_t qkvWidth, int32_t betaWidth);

}  // extern "C"
