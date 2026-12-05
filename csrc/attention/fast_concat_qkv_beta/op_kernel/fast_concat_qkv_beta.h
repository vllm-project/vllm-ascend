// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace qkv_beta_concat {

constexpr int32_t kRowsPerBatch = 8;
constexpr int32_t kUbAlignElements = 16;
constexpr uint32_t kUbBytes = 128U * 1024U;

}  // namespace qkv_beta_concat
