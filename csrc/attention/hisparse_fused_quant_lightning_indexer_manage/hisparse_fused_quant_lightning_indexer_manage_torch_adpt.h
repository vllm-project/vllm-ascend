/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Ported from nanovllm-DSA-offload ops/fused_li_manage_mtp (unchanged semantics;
 * symbol-isolated namespaces to coexist with the existing fused_li_manage ops).
 */

#pragma once

#include "../../aclnn_torch_adapter/op_api_common.h"
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#ifdef VLLM_HISPARSE_LIM_ARCH35

#include <limits>

#include "op_kernel/arch35/lim_payload_layout.h"
#include "op_kernel/arch35/lim_request_limits.h"

namespace vllm_ascend {
inline void check_hisparse_fused_quant_lightning_indexer_manage(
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
  constexpr int64_t kTopK = lim_request_limits::TOPK;
  constexpr int64_t kMissCapacity = lim_request_limits::MISS_CAPACITY;
  constexpr int64_t kBlock = lim_request_limits::BLOCK_SIZE;
  constexpr int64_t kHeadDim = lim_request_limits::HEAD_DIM;
  constexpr int64_t kMaxSourceCapacity = lim_payload_layout::MAX_SOURCE_CAPACITY;
  TORCH_CHECK(query.dim() == 3 && query.size(0) > 0 &&
                  (query.size(1) == lim_request_limits::QUERY_HEADS_SMALL ||
                   query.size(1) == lim_request_limits::QUERY_HEADS_LARGE) &&
                  query.size(2) == kHeadDim &&
                  query.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "query must be float8_e4m3fn [T,32|64,128].");
  const int64_t total_queries = query.size(0);
  const int64_t heads = query.size(1);
  TORCH_CHECK(index_weights.dim() == 2 && index_weights.size(0) == total_queries &&
                  index_weights.size(1) == heads &&
                  index_weights.scalar_type() == at::kBFloat16 &&
                  index_weights.stride(1) == 1 && index_weights.stride(0) >= heads,
              "index_weights must be BF16 [T,H] with only T-axis stride.");
  TORCH_CHECK(query_dequant_scale.dim() == 2 &&
                  query_dequant_scale.size(0) == total_queries &&
                  query_dequant_scale.size(1) == heads &&
                  query_dequant_scale.scalar_type() == at::kFloat,
              "query_dequant_scale must be FP32 [T,H].");
  TORCH_CHECK(index_key_cache.dim() == 4 && index_key_cache.size(0) > 0 &&
                  index_key_cache.size(1) == kBlock && index_key_cache.size(2) == 1 &&
                  index_key_cache.size(3) == kHeadDim &&
                  index_key_cache.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "index_key_cache must be float8_e4m3fn [blocks,128,1,128].");
  TORCH_CHECK(index_key_dequant_scale.dim() == 3 &&
                  index_key_dequant_scale.size(0) == index_key_cache.size(0) &&
                  index_key_dequant_scale.size(1) == kBlock &&
                  index_key_dequant_scale.size(2) == 1 &&
                  index_key_dequant_scale.scalar_type() == at::kFloat,
              "index_key_dequant_scale must be FP32 [blocks,128,1].");
  TORCH_CHECK(index_key_cache.stride(1) == kHeadDim &&
                  index_key_cache.stride(2) == kHeadDim && index_key_cache.stride(3) == 1 &&
                  index_key_dequant_scale.stride(1) == 1 &&
                  index_key_dequant_scale.stride(2) == 1,
              "key tensors may only be strided on the block axis.");
  constexpr auto kMaxStride = std::numeric_limits<uint32_t>::max();
  TORCH_CHECK(index_key_cache.stride(0) >= kBlock * kHeadDim &&
                  index_key_cache.stride(0) <= kMaxStride &&
                  index_key_dequant_scale.stride(0) >= kBlock &&
                  index_key_dequant_scale.stride(0) <= kMaxStride &&
                  index_weights.stride(0) <= kMaxStride,
              "key, key-scale and weight outer strides must fit the A5 tiling limits.");
  TORCH_CHECK(index_block_table.dim() == 2 && index_block_table.size(0) > 0 &&
                  index_block_table.size(1) > 0 &&
                  index_block_table.size(1) * kBlock <= kMaxSourceCapacity,
              "index_block_table must be non-empty and cover at most 2^21 tokens.");
  const int64_t batch = index_block_table.size(0);
  const int64_t source_capacity = index_block_table.size(1) * kBlock;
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
  TORCH_CHECK(total_queries <= batch * lim_request_limits::MAX_ROUTES,
              "query capacity must be at most 14 rows per request.");
  TORCH_CHECK(cache_slots_pool.dim() == 2 && cache_slots_pool.size(0) > 0 &&
                  cache_slots_pool.size(1) == source_capacity,
              "cache_slots_pool must be [POOL_SIZE,index_block_table.size(1)*128].");
  TORCH_CHECK(topk_src_ids.dim() == 3 &&
                  topk_src_ids.size(0) == total_queries &&
                  topk_src_ids.size(1) == 1 &&
                  topk_src_ids.size(2) == kTopK &&
                  topk_dst_slots.sizes() == topk_src_ids.sizes(),
              "topk outputs must be [T,1,2048].");
  TORCH_CHECK(topk_miss_counts.dim() == 1 &&
                  topk_miss_counts.size(0) == total_queries,
              "topk_miss_counts must be [T].");
  TORCH_CHECK(miss_src_ids.dim() == 2 && miss_src_ids.size(0) == batch &&
                  miss_src_ids.size(1) == kMissCapacity &&
                  miss_dst_slots.sizes() == miss_src_ids.sizes(),
              "miss outputs must be [B,32768].");
  batch_vector(miss_counts, "miss_counts");
  const at::Tensor int_tensors[] = {index_block_table, resident_block_table, hot_block_table, actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts};
  for (const auto& tensor : int_tensors)
    TORCH_CHECK(tensor.scalar_type() == at::kInt, "metadata and outputs must be int32.");
  const auto device = query.device();
  TORCH_CHECK(device.is_privateuseone() || query.is_meta(),
              "all tensors must be on NPU or Meta.");
  const at::Tensor tensors[] = {index_weights, query_dequant_scale, query,
      index_key_dequant_scale, index_key_cache, index_block_table, resident_block_table, hot_block_table, actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool,
      topk_src_ids, topk_dst_slots, topk_miss_counts, miss_src_ids,
      miss_dst_slots, miss_counts};
  for (const auto& tensor : tensors)
    TORCH_CHECK(tensor.device() == device, "all tensors must be on one device.");
  for (const at::Tensor* tensor : {&query_dequant_scale, &query, &index_block_table, &resident_block_table, &hot_block_table,
           &actual_seq_lengths_query, &actual_seq_lengths_key,
           &num_valid_rows, &is_first_fill,
           &req_pool_entries, &cache_slots_pool, &topk_src_ids, &topk_dst_slots,
           &topk_miss_counts, &miss_src_ids, &miss_dst_slots, &miss_counts})
    TORCH_CHECK(tensor->is_contiguous(), "all tensors except weights/key/key-scale must be contiguous.");
}

inline void npu_hisparse_fused_quant_lightning_indexer_manage(
    const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
    const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
    const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
    int64_t kv_block_size, int64_t resident_hot_block_null_value,
    const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
    const at::Tensor& actual_seq_lengths_query, const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
    const at::Tensor& req_pool_entries,
    at::Tensor cache_slots_pool, at::Tensor topk_src_ids, at::Tensor topk_dst_slots,
    at::Tensor topk_miss_counts, at::Tensor miss_src_ids, at::Tensor miss_dst_slots,
    at::Tensor miss_counts) {
  check_hisparse_fused_quant_lightning_indexer_manage(index_weights, query_dequant_scale,
      query, index_key_dequant_scale, index_key_cache, index_block_table,
      kv_block_size, resident_hot_block_null_value, resident_block_table, hot_block_table,
      actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool,
      topk_src_ids, topk_dst_slots, topk_miss_counts, miss_src_ids,
      miss_dst_slots, miss_counts);
  const c10_npu::OptionalNPUGuard guard(query.device());
  const int64_t key_stride = index_key_cache.stride(0);
  const int64_t scale_stride = index_key_dequant_scale.stride(0);
  const int64_t weight_stride = index_weights.stride(0);
  EXEC_NPU_CMD(aclnnHisparseFusedQuantLightningIndexerManage,
      index_weights, query_dequant_scale, query, index_key_dequant_scale,
      index_key_cache, index_block_table, resident_block_table, hot_block_table,
      actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool,
      kv_block_size, resident_hot_block_null_value, key_stride, scale_stride, weight_stride,
      topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots,
      miss_counts, cache_slots_pool);
}
} // namespace vllm_ascend

#else

#include "op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_constants.h"

namespace vllm_ascend {

// QLIM and QLIH use the same packed INT8 inputs and six plan outputs.
// Return the normalized strides so a single-page view can have any outer stride.
struct HisparseIndexStrides {
  int64_t key;
  int64_t scale;
};

inline HisparseIndexStrides check_hisparse_fused_quant_lightning_indexer_manage(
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
  constexpr int64_t kTopK = HisparseLIMQuantConfig::TOPK;
  constexpr int64_t kMissCapacity = HisparseLIMQuantConfig::MISS_CAPACITY;
  constexpr int64_t kBlockSize = HisparseLIMQuantConfig::CACHE_BLOCK_SIZE;
  TORCH_CHECK(query.dim() == 3 &&
                  (query.size(1) == HisparseLIMQuantConfig::QUERY_HEADS_SMALL ||
                   query.size(1) == HisparseLIMQuantConfig::QUERY_HEADS_LARGE) &&
                  query.size(2) == HisparseLIMQuantConfig::HEAD_DIM && query.size(0) > 0,
              "LIM-QUANT query must be [T, H, 128], H=32 or 64 and T>0.");
  const int64_t total_queries = query.size(0);
  TORCH_CHECK(index_weights.dim() == 2 && index_weights.size(0) == total_queries &&
                  index_weights.size(1) == query.size(1),
              "LIM-QUANT index_weights must be [T, H].");
  TORCH_CHECK(query_dequant_scale.sizes() == index_weights.sizes(),
              "LIM-QUANT query_dequant_scale must be [T, H].");
  TORCH_CHECK(index_key_cache.dim() == 4 && index_key_cache.size(0) > 0 &&
                  index_key_cache.size(1) == kBlockSize &&
                  index_key_cache.size(2) == HisparseLIMQuantConfig::KEY_HEADS &&
                  index_key_cache.size(3) == HisparseLIMQuantConfig::HEAD_DIM,
              "LIM-QUANT index_key_cache must be [blocks, 128, 1, 128].");
  TORCH_CHECK(index_key_dequant_scale.dim() == 3 &&
                  index_key_dequant_scale.size(0) == index_key_cache.size(0) &&
                  index_key_dequant_scale.size(1) == kBlockSize &&
                  index_key_dequant_scale.size(2) == HisparseLIMQuantConfig::KEY_HEADS,
              "LIM-QUANT index_key_dequant_scale must be [blocks, 128, 1].");
  TORCH_CHECK(index_block_table.dim() == 2 && index_block_table.size(0) > 0 &&
                  index_block_table.size(1) > 0 && index_block_table.size(1) <= HisparseLIMQuantConfig::MAX_BLOCKS_PER_REQUEST,
              "LIM-QUANT index_block_table must be non-empty [B, max_blocks], max_blocks<=16384.");
  const int64_t batch_size = index_block_table.size(0);
  TORCH_CHECK(total_queries <= batch_size * HisparseLIMQuantConfig::MAX_ROUTES,
              "LIM-QUANT query capacity must satisfy T <= 14B.");
  TORCH_CHECK(kv_block_size >= 1 && kv_block_size <= 4096 &&
                  (kv_block_size & (kv_block_size - 1)) == 0,
              "LIM-QUANT kv_block_size must be a power of two in [1, 4096].");
  TORCH_CHECK(resident_hot_block_null_value >= INT32_MIN &&
                  resident_hot_block_null_value <= INT32_MAX,
              "LIM-QUANT resident_hot_block_null_value must fit int32.");
  TORCH_CHECK(resident_block_table.dim() == 2 && resident_block_table.size(0) == batch_size &&
                  resident_block_table.size(1) > 0 && resident_block_table.size(1) <= INT32_MAX &&
                  hot_block_table.dim() == 2 && hot_block_table.size(0) == batch_size &&
                  hot_block_table.size(1) > 0 && hot_block_table.size(1) <= INT32_MAX,
              "LIM-QUANT resident_block_table and hot_block_table must be nonempty [B, columns].");
  TORCH_CHECK(num_valid_rows.dim() == 1 && num_valid_rows.size(0) == 1,
              "LIM-QUANT num_valid_rows must be [1].");
  auto check_batch_vector = [batch_size](const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.dim() == 1 && tensor.size(0) == batch_size, name, " must be [B].");
  };
  check_batch_vector(actual_seq_lengths_query, "actual_seq_lengths_query");
  check_batch_vector(actual_seq_lengths_key, "actual_seq_lengths_key");
  check_batch_vector(is_first_fill, "is_first_fill");
  check_batch_vector(req_pool_entries, "req_pool_entries");
  TORCH_CHECK(cache_slots_pool.dim() == 2 && cache_slots_pool.size(0) > 0 &&
                  cache_slots_pool.size(1) == index_block_table.size(1) * kBlockSize,
              "LIM-QUANT cache_slots_pool width must equal max_blocks*128.");
  TORCH_CHECK(topk_src_ids.dim() == 3 && topk_src_ids.size(0) == total_queries &&
                  topk_src_ids.size(1) == 1 && topk_src_ids.size(2) == kTopK &&
                  topk_dst_slots.sizes() == topk_src_ids.sizes(),
              "LIM-QUANT topk outputs must be [T, 1, 2048].");
  TORCH_CHECK(topk_miss_counts.dim() == 1 && topk_miss_counts.size(0) == total_queries,
              "LIM-QUANT topk_miss_counts must be [T].");
  TORCH_CHECK(miss_src_ids.dim() == 2 && miss_src_ids.size(0) == batch_size &&
                  miss_src_ids.size(1) == kMissCapacity &&
                  miss_dst_slots.sizes() == miss_src_ids.sizes(),
              "LIM-QUANT miss outputs must be [B, 32768].");
  check_batch_vector(miss_counts, "miss_counts");

  TORCH_CHECK(query.scalar_type() == at::kChar &&
                  index_key_cache.scalar_type() == at::kChar,
              "LIM-QUANT query/index_key_cache must be int8.");
  TORCH_CHECK(index_weights.scalar_type() == at::kBFloat16,
              "LIM-QUANT index_weights must be bf16.");
  TORCH_CHECK(query_dequant_scale.scalar_type() == at::kHalf &&
                  index_key_dequant_scale.scalar_type() == at::kHalf,
              "LIM-QUANT dequant scales must be fp16.");
  const at::Tensor int_tensors[] = {
      resident_block_table, hot_block_table, index_block_table, actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries,
      cache_slots_pool, topk_src_ids, topk_dst_slots, topk_miss_counts,
      miss_src_ids, miss_dst_slots, miss_counts};
  for (const auto& tensor : int_tensors) {
    TORCH_CHECK(tensor.scalar_type() == at::kInt, "LIM-QUANT metadata and outputs must be int32.");
  }
  constexpr int64_t kKeyBlockElements = kBlockSize * HisparseLIMQuantConfig::HEAD_DIM;
  TORCH_CHECK(index_key_cache.stride(1) == HisparseLIMQuantConfig::HEAD_DIM &&
                  index_key_cache.stride(3) == 1 && index_key_dequant_scale.stride(1) == 1,
              "LIM-QUANT key and key-scale must be contiguous within each block.");
  // The outer stride of a single-block tensor is never used.
  const int64_t key_stride = index_key_cache.size(0) == 1 ? kKeyBlockElements : index_key_cache.stride(0);
  const int64_t scale_stride = index_key_dequant_scale.size(0) == 1 ? kBlockSize : index_key_dequant_scale.stride(0);
  TORCH_CHECK(key_stride >= kKeyBlockElements && key_stride <= UINT32_MAX &&
                  scale_stride >= kBlockSize && scale_stride <= UINT32_MAX,
              "LIM-QUANT key and key-scale block strides must cover one block and fit uint32.");

  const at::Tensor contiguous_tensors[] = {
      index_weights, query_dequant_scale, query,
      index_block_table, resident_block_table, hot_block_table,
      actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows,
      is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts};
  const auto device = query.device();
  TORCH_CHECK(index_key_cache.device() == device && index_key_dequant_scale.device() == device,
              "all LIM-QUANT tensors must be on the same NPU.");
  for (const auto& tensor : contiguous_tensors) {
    TORCH_CHECK(tensor.device() == device, "all LIM-QUANT tensors must be on the same NPU.");
    TORCH_CHECK(tensor.is_contiguous(), "all LIM-QUANT tensors except key and key-scale must be contiguous.");
  }
  return {key_stride, scale_stride};
}

inline void npu_hisparse_fused_quant_lightning_indexer_manage(
    const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
    const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
    const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
    int64_t kv_block_size, int64_t resident_hot_block_null_value,
    const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
    const at::Tensor& req_pool_entries, at::Tensor cache_slots_pool,
    at::Tensor topk_src_ids, at::Tensor topk_dst_slots,
    at::Tensor topk_miss_counts, at::Tensor miss_src_ids,
    at::Tensor miss_dst_slots, at::Tensor miss_counts) {
  TORCH_CHECK(query.device().is_privateuseone(), "LIM-QUANT tensors must be on NPU.");
  const auto strides = check_hisparse_fused_quant_lightning_indexer_manage(
      index_weights, query_dequant_scale, query, index_key_dequant_scale, index_key_cache,
      index_block_table, kv_block_size, resident_hot_block_null_value, resident_block_table,
      hot_block_table, actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows,
      is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids, topk_dst_slots,
      topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
  const int64_t key_stride = strides.key;
  const int64_t scale_stride = strides.scale;
  const c10_npu::OptionalNPUGuard guard(query.device());
  const int64_t weight_stride = index_weights.stride(0);
  EXEC_NPU_CMD(aclnnHisparseFusedQuantLightningIndexerManage,
      index_weights, query_dequant_scale, query, index_key_dequant_scale,
      index_key_cache, index_block_table, resident_block_table, hot_block_table,
      actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows,
      is_first_fill, req_pool_entries, cache_slots_pool,
      kv_block_size, resident_hot_block_null_value, key_stride, scale_stride, weight_stride,
      topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots,
      miss_counts, cache_slots_pool);
}

}  // namespace vllm_ascend

#endif

namespace vllm_ascend {
inline void hisparse_fused_quant_lightning_indexer_manage_meta(
    const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
    const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
    const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
    int64_t kv_block_size, int64_t resident_hot_block_null_value,
    const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
    const at::Tensor& actual_seq_lengths_query, const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
    const at::Tensor& req_pool_entries, at::Tensor cache_slots_pool, at::Tensor topk_src_ids,
    at::Tensor topk_dst_slots, at::Tensor topk_miss_counts, at::Tensor miss_src_ids,
    at::Tensor miss_dst_slots, at::Tensor miss_counts)
{
#ifdef VLLM_HISPARSE_LIM_ARCH35
    check_hisparse_fused_quant_lightning_indexer_manage(
        index_weights, query_dequant_scale, query, index_key_dequant_scale, index_key_cache,
        index_block_table, kv_block_size, resident_hot_block_null_value, resident_block_table,
        hot_block_table, actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows,
        is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids, topk_dst_slots,
        topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
#endif
}
}  // namespace vllm_ascend
