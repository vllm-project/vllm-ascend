// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <ATen/ATen.h>
#include <limits>

#include "op_host/qlih_shapes.h"

namespace qlih {
struct IndexStrides {
  int64_t key;
  int64_t scale;
  int64_t weight;
};

// Validate tensor metadata only, including for graph capture and Meta dispatch.
inline IndexStrides CheckInputs(
    const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
    const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
    const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
    int64_t kv_block_size, int64_t resident_hot_block_null_value,
    const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
    const at::Tensor& req_pool_entries, const at::Tensor& cache_slots_pool,
    const at::Tensor& topk_src_ids, const at::Tensor& topk_dst_slots,
    const at::Tensor& topk_miss_counts, const at::Tensor& miss_src_ids,
    const at::Tensor& miss_dst_slots, const at::Tensor& miss_counts) {
#ifdef VLLM_HISPARSE_QLIH_ARCH35
  constexpr auto kIndexType = at::ScalarType::Float8_e4m3fn;
  constexpr auto kScaleType = at::kFloat;
#else
  constexpr auto kIndexType = at::kChar;
  constexpr auto kScaleType = at::kHalf;
#endif
  TORCH_CHECK(query.dim() == 3 && query.size(0) > 0 &&
                  (query.size(1) == 32 || query.size(1) == 64) &&
                  query.size(2) == HEAD_DIM && query.scalar_type() == kIndexType,
              "query must be ", kIndexType, " [T,32|64,128].");
  const int64_t total_queries = query.size(0);
  const int64_t heads = query.size(1);
  TORCH_CHECK(index_weights.dim() == 2 && index_weights.size(0) == total_queries &&
                  index_weights.size(1) == heads && index_weights.scalar_type() == at::kBFloat16,
              "index_weights must be BF16 [T,H].");
  TORCH_CHECK(query_dequant_scale.sizes() == index_weights.sizes() &&
                  query_dequant_scale.scalar_type() == kScaleType,
              "query_dequant_scale must be ", kScaleType, " [T,H].");
  TORCH_CHECK(index_key_cache.dim() == 4 && index_key_cache.size(0) > 0 &&
                  index_key_cache.size(1) == BLOCK_SIZE && index_key_cache.size(2) == 1 &&
                  index_key_cache.size(3) == HEAD_DIM && index_key_cache.scalar_type() == kIndexType,
              "index_key_cache must be ", kIndexType, " [blocks,128,1,128].");
  TORCH_CHECK(index_key_dequant_scale.dim() == 3 &&
                  index_key_dequant_scale.size(0) == index_key_cache.size(0) &&
                  index_key_dequant_scale.size(1) == BLOCK_SIZE &&
                  index_key_dequant_scale.size(2) == 1 && index_key_dequant_scale.scalar_type() == kScaleType,
              "index_key_dequant_scale must be ", kScaleType, " [blocks,128,1].");
  TORCH_CHECK(index_key_cache.stride(1) == HEAD_DIM && index_key_cache.stride(3) == 1 &&
                  index_key_dequant_scale.stride(1) == 1,
              "key and key-scale must be contiguous within each block.");
#ifdef VLLM_HISPARSE_QLIH_ARCH35
  TORCH_CHECK(index_key_cache.stride(2) == HEAD_DIM && index_key_dequant_scale.stride(2) == 1,
              "A5 key tensors may only be strided on the block axis.");
  TORCH_CHECK(index_weights.stride(1) == 1 && index_weights.stride(0) >= heads,
              "A5 index_weights may only be strided on the T axis.");
  const IndexStrides strides{index_key_cache.stride(0), index_key_dequant_scale.stride(0),
                             index_weights.stride(0)};
#else
  TORCH_CHECK(index_weights.is_contiguous(), "A3 index_weights must be contiguous.");
  // A3 accepts singleton views with arbitrary unused outer strides.
  const bool single_block = index_key_cache.size(0) == 1;
  const IndexStrides strides{single_block ? BLOCK_SIZE * HEAD_DIM : index_key_cache.stride(0),
                             single_block ? BLOCK_SIZE : index_key_dequant_scale.stride(0), heads};
#endif
  constexpr auto kMaxStride = std::numeric_limits<uint32_t>::max();
  TORCH_CHECK(strides.key >= BLOCK_SIZE * HEAD_DIM && strides.key <= kMaxStride &&
                  strides.scale >= BLOCK_SIZE && strides.scale <= kMaxStride && strides.weight <= kMaxStride,
              "outer strides must span the inner dimensions and fit uint32.");
  TORCH_CHECK(index_block_table.dim() == 2 && index_block_table.size(0) > 0 &&
                  index_block_table.size(1) > 0 &&
                  index_block_table.size(1) <= MAX_SOURCE / BLOCK_SIZE,
              "index_block_table must be non-empty and cover at most 2^21 tokens.");
  const int64_t batch = index_block_table.size(0);
  const int64_t source_capacity = index_block_table.size(1) * BLOCK_SIZE;
  auto batch_vector = [batch](const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == batch, name, " must be [B].");
  };
  batch_vector(actual_seq_lengths_query, "actual_seq_lengths_query");
  batch_vector(actual_seq_lengths_key, "actual_seq_lengths_key");
  batch_vector(is_first_fill, "is_first_fill");
  batch_vector(req_pool_entries, "req_pool_entries");
  TORCH_CHECK(num_valid_rows.dim() == 1 && num_valid_rows.size(0) == 1,
              "num_valid_rows must be [1].");
  TORCH_CHECK(kv_block_size >= 1 && kv_block_size <= 4096 &&
                  (kv_block_size & (kv_block_size - 1)) == 0,
              "kv_block_size must be a power of two in [1,4096].");
  TORCH_CHECK(resident_hot_block_null_value >= std::numeric_limits<int32_t>::min() &&
                  resident_hot_block_null_value <= std::numeric_limits<int32_t>::max(),
              "resident_hot_block_null_value must fit int32.");
  for (const auto& table : {resident_block_table, hot_block_table})
    TORCH_CHECK(table.dim() == 2 && table.size(0) == batch && table.size(1) > 0 &&
                    table.size(1) <= std::numeric_limits<int32_t>::max(),
                "resident and hot block tables must be nonempty [B, columns].");
  TORCH_CHECK(cache_slots_pool.dim() == 2 && cache_slots_pool.size(0) > 0 &&
                  cache_slots_pool.size(1) == source_capacity,
              "cache_slots_pool must be [POOL_SIZE,index_block_table.size(1)*128].");
  TORCH_CHECK(topk_src_ids.dim() == 3 &&
                  topk_src_ids.size(0) == total_queries &&
                  topk_src_ids.size(1) == 1 &&
                  topk_src_ids.size(2) == TOPK &&
                  topk_dst_slots.sizes() == topk_src_ids.sizes(),
              "topk outputs must be [T,1,2048].");
  TORCH_CHECK(topk_miss_counts.dim() == 1 &&
                  topk_miss_counts.size(0) == total_queries,
              "topk_miss_counts must be [T].");
  TORCH_CHECK(miss_src_ids.dim() == 2 && miss_src_ids.size(0) == batch &&
                  miss_src_ids.size(1) == MAX_PLAN &&
                  miss_dst_slots.sizes() == miss_src_ids.sizes(),
              "miss outputs must be [B,32768].");
  batch_vector(miss_counts, "miss_counts");

  const auto device = query.device();
  TORCH_CHECK(device.is_privateuseone() || query.is_meta(), "all tensors must be on NPU or Meta.");
  TORCH_CHECK(index_weights.device() == device && query_dequant_scale.device() == device &&
                  index_key_cache.device() == device && index_key_dequant_scale.device() == device,
              "all indexer inputs must be on one device.");
  TORCH_CHECK(query.is_contiguous() && query_dequant_scale.is_contiguous(),
              "query and query_dequant_scale must be contiguous.");
  for (const auto* tensor : {&index_block_table, &resident_block_table, &hot_block_table,
                             &actual_seq_lengths_query, &actual_seq_lengths_key,
                             &num_valid_rows, &is_first_fill, &req_pool_entries, &cache_slots_pool,
                             &topk_src_ids, &topk_dst_slots, &topk_miss_counts,
                             &miss_src_ids, &miss_dst_slots, &miss_counts}) {
    TORCH_CHECK(tensor->device() == device && tensor->scalar_type() == at::kInt && tensor->is_contiguous(),
                "metadata and outputs must be contiguous int32 on the query device.");
  }
  return strides;
}
}  // namespace qlih
