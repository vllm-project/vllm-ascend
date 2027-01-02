#include <tuple>

#include "c8_ops_common.h"

namespace nanovllm_dsa_a5_impl {
namespace {
constexpr int64_t kQueriesPerRequest = 4;

void CheckQuantLightningIndexerSorted(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& weights,
    const at::Tensor& query_dequant_scale,
    const at::Tensor& key_dequant_scale,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& block_table,
    const at::Tensor& sorted_indices_out) {
  TORCH_CHECK(
      query.dim() == 3 && query.size(0) > 0 &&
          query.size(1) == 32 && query.size(2) == kIndexerDim &&
          query.scalar_type() == at::ScalarType::Float8_e4m3fn,
      "sorted C8 QLI query must be FP8 E4M3 [4*B,32,128].");
  const int64_t batch = actual_seq_lengths_query.numel();
  TORCH_CHECK(
      batch > 0 && query.size(0) == batch * kQueriesPerRequest &&
          actual_seq_lengths_query.dim() == 1 &&
          actual_seq_lengths_key.dim() == 1 &&
          actual_seq_lengths_key.numel() == batch,
      "sorted C8 QLI currently requires MTP3 cumulative Q lengths [B].");
  TORCH_CHECK(
      key.dim() == 4 && key.size(0) > 0 &&
          key.size(1) == kBlockSize && key.size(2) == 1 &&
          key.size(3) == kIndexerDim &&
          key.scalar_type() == at::ScalarType::Float8_e4m3fn,
      "sorted C8 QLI key must be FP8 E4M3 [blocks,128,1,128].");
  TORCH_CHECK(
      weights.dim() == 2 && weights.size(0) == query.size(0) &&
          weights.size(1) == query.size(1) &&
          weights.scalar_type() == at::kBFloat16 &&
          query_dequant_scale.sizes() == weights.sizes() &&
          query_dequant_scale.scalar_type() == at::kFloat,
      "sorted C8 QLI weights/scales must be BF16/FP32 [4*B,32].");
  TORCH_CHECK(
      key_dequant_scale.dim() == 3 &&
          key_dequant_scale.size(0) == key.size(0) &&
          key_dequant_scale.size(1) == kBlockSize &&
          key_dequant_scale.size(2) == 1 &&
          key_dequant_scale.scalar_type() == at::kFloat,
      "sorted C8 QLI key scales must be FP32 [blocks,128,1].");
  TORCH_CHECK(
      block_table.dim() == 2 && block_table.size(0) == batch &&
          block_table.size(1) > 0 &&
          block_table.size(1) * kBlockSize <= kMaxSourceCapacity,
      "sorted C8 QLI block table must be INT32 [B,source/128].");
  TORCH_CHECK(
      sorted_indices_out.dim() == 3 &&
          sorted_indices_out.size(0) == query.size(0) &&
          sorted_indices_out.size(1) == 1 &&
          sorted_indices_out.size(2) == kSparseCount &&
          sorted_indices_out.scalar_type() == at::kInt,
      "sorted C8 QLI output must be INT32 [4*B,1,2048].");
  for (const at::Tensor* tensor : {
           &actual_seq_lengths_query, &actual_seq_lengths_key,
           &block_table}) {
    TORCH_CHECK(tensor->scalar_type() == at::kInt,
                "sorted C8 QLI metadata must use INT32.");
  }
  CheckOneDeviceAndContiguous(
      query,
      {&query, &key, &weights, &query_dequant_scale,
       &key_dequant_scale, &actual_seq_lengths_query,
       &actual_seq_lengths_key, &block_table, &sorted_indices_out},
      "sorted C8 QLI");
}
}  // namespace

void QuantLightningIndexerSortedOutNpu(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& weights,
    const at::Tensor& query_dequant_scale,
    const at::Tensor& key_dequant_scale,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& block_table,
    at::Tensor sorted_indices_out) {
  CheckQuantLightningIndexerSorted(
      query, key, weights, query_dequant_scale, key_dequant_scale,
      actual_seq_lengths_query, actual_seq_lengths_key, block_table,
      sorted_indices_out);
  auto keepalive = std::make_tuple(
      query, key, weights, query_dequant_scale, key_dequant_scale,
      actual_seq_lengths_query, actual_seq_lengths_key, block_table,
      sorted_indices_out);
  EXEC_NPU_CMD_ORDERED(
      aclnnA5QuantLightningIndexerSorted,
      keepalive,
      query,
      key,
      weights,
      query_dequant_scale,
      key_dequant_scale,
      actual_seq_lengths_query,
      actual_seq_lengths_key,
      block_table,
      sorted_indices_out);
}

void QuantLightningIndexerSortedOutMeta(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    at::Tensor) {
}
}  // namespace nanovllm_dsa_a5_impl

TORCH_LIBRARY_IMPL(nanovllm_dsa, PrivateUse1, m) {
  m.impl(
      "quant_lightning_indexer_sorted_out",
      &nanovllm_dsa_a5_impl::QuantLightningIndexerSortedOutNpu);
}

TORCH_LIBRARY_IMPL(nanovllm_dsa, Meta, m) {
  m.impl(
      "quant_lightning_indexer_sorted_out",
      &nanovllm_dsa_a5_impl::QuantLightningIndexerSortedOutMeta);
}
