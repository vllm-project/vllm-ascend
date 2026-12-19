/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */

#ifndef HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_CONSTANTS_H
#define HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_CONSTANTS_H

#include <cstdint>

namespace HisparseLIMQuantConfig {

constexpr uint32_t TOPK = 2048U;
constexpr uint32_t MISS_CAPACITY = 32768U;
constexpr uint32_t CACHE_BLOCK_SIZE = 128U;
constexpr uint32_t MIN_CONTIGUOUS_KV_BLOCK_SIZE = 64U;
constexpr uint32_t HEAD_DIM = 128U;
constexpr uint32_t KEY_HEADS = 1U;
constexpr uint32_t QUERY_HEADS_SMALL = 32U;
constexpr uint32_t QUERY_HEADS_LARGE = 64U;
constexpr uint32_t MAX_ROUTES = 14U;
constexpr uint32_t MATURE_UNION_MAX_ROUTES = 4U;
constexpr uint32_t MAX_BLOCKS_PER_REQUEST = 1U << 14U;
constexpr uint32_t MAX_SOURCE_CAPACITY = 1U << 21U;
constexpr uint32_t MAX_CACHE_TOKENS = 32640U;

constexpr int32_t REQUEST_STATE_NON_OFFLOAD = -3;
constexpr int32_t REQUEST_STATE_FIRST_DECODE = -2;
constexpr int32_t REQUEST_STATE_STEADY = -1;
constexpr int32_t REQUEST_STATE_MIXED_STEADY = -4;
constexpr int32_t REQUEST_STATE_MIXED_FIRST_FILL = -5;
constexpr int32_t PADDING_SOURCE_ID = -1;

}  // namespace HisparseLIMQuantConfig

#endif  // HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_CONSTANTS_H
