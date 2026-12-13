// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include <cstdint>

namespace vllm_ascend::mxfp4_simd {
inline constexpr uint32_t HEAD_SIZE = 256;
inline constexpr uint32_t TILE_ROWS = 32;
}  // namespace vllm_ascend::mxfp4_simd

// Device layout mirroring the fields registered under op_host.
struct Mxfp4FwhtSimdOutTilingData {
  uint64_t partition;
};
