// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_CONTRACT_H
#define VLLM_HISPARSE_QLIH_QLI_V2_CONTRACT_H

#include <cstdint>
namespace qlih {

constexpr int64_t TOPK = 2048;
constexpr int64_t BLOCK_SIZE = 128;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t MAX_ROUTES = 4;
constexpr int64_t REQUEST_ROUTE_LIMIT = 4;
constexpr uint64_t UB_BYTES = 216U * 1024U;
constexpr int64_t MIX_AIV_PER_AIC = 2;
constexpr int64_t FILL_TILE_TOKENS = 16384;
constexpr int64_t ALIGNMENT_BYTES = 32;
constexpr int64_t VECTOR_BYTES = 256;
constexpr int64_t VECTOR_U16_LANES = 128;
constexpr int64_t VECTOR_U32_LANES = 64;
constexpr int64_t CUBE_TILE_ROWS = 16;
} // namespace qlih
#endif
