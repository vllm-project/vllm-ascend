#include <cmath>
#include <tuple>
#include "c8_ops_common.h"
// 来源及适配：docs/reference_copy_sfa_a5.md。
namespace {
void Check(const at::Tensor& query,
    const at::Tensor& hbm_kv_bytes,
    const at::Tensor& dram_kv_bytes,
    const at::Tensor& hbm_block_table,
    const at::Tensor& dram_block_table,
    const at::Tensor& sparse_and_tail_slots,
    const at::Tensor& sparse_and_tail_src_ids,
    const at::Tensor& per_query_miss_counts,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& resident_seq_lengths,
    const at::Tensor& copy_src_ids,
    const at::Tensor& copy_dst_slots,
    const at::Tensor& copy_counts,
    double scale_value, const at::Tensor& attention_out) {
  const auto b = copy_counts.numel();
  const auto t = query.dim() == 3 ? query.size(0) : 0;
  TORCH_CHECK(query.dim() == 3 && t > 0 && query.size(2) == 576 &&
      query.size(1) > 0 && (query.size(1) <= 64 || query.size(1) == 128),
      "fused_copy_sfa_c8 query must be [T,H,576], H=1..64 or 128");
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 || query.scalar_type() == at::kHalf,
      "query must be bf16/fp16");
  TORCH_CHECK(copy_counts.dim() == 1 && b > 0 && t >= b && t <= 4 * b,
      "copy_counts must be [B], B <= T <= 4B");
  for (const auto* cache : {&hbm_kv_bytes, &dram_kv_bytes}) {
    TORCH_CHECK(cache->dim() == 4 && cache->size(0) > 0 && cache->size(1) == 128 &&
        cache->size(2) == 1 && cache->size(3) == 656 && cache->scalar_type() == at::kChar,
        "KV caches must be int8 [blocks,128,1,656] byte views of FP8 E4M3 packed KV");
  }
  for (const auto* table : {&hbm_block_table, &dram_block_table}) {
    TORCH_CHECK(table->dim() == 2 && table->size(0) == b && table->size(1) > 0 &&
        table->size(1) <= 2048, "block tables must be [B,1..2048]");
  }
  for (const auto* ids : {&sparse_and_tail_slots, &sparse_and_tail_src_ids}) {
    TORCH_CHECK(ids->dim() == 3 && ids->size(0) == t && ids->size(1) == 1 &&
        (ids->size(2) == 2304 || ids->size(2) == 2308),
        "MTP attention indices must be [T,1,2304 or 2308]");
  }
  TORCH_CHECK(sparse_and_tail_slots.sizes() == sparse_and_tail_src_ids.sizes(),
      "slot/source attention widths must match");
  for (const auto* ids : {&copy_src_ids, &copy_dst_slots}) {
    TORCH_CHECK(ids->dim() == 3 && ids->size(0) == b && ids->size(1) == 1 &&
        ids->size(2) == 16384, "union copy indices must be [B,1,16384]");
  }
  TORCH_CHECK(per_query_miss_counts.dim() == 1 && per_query_miss_counts.size(0) == t &&
      actual_seq_lengths_query.dim() == 1 && actual_seq_lengths_query.size(0) == b &&
      resident_seq_lengths.dim() == 1 && resident_seq_lengths.size(0) == b,
      "misses [T], query ends and resident lengths [B] required");
  for (const auto* meta : {&hbm_block_table, &dram_block_table, &sparse_and_tail_slots, &sparse_and_tail_src_ids, &per_query_miss_counts, &actual_seq_lengths_query, &resident_seq_lengths, &copy_src_ids, &copy_dst_slots, &copy_counts}) {
    TORCH_CHECK(meta->scalar_type() == at::kInt, "all metadata must be int32");
  }
  TORCH_CHECK(attention_out.dim() == 3 && attention_out.size(0) == t &&
      attention_out.size(1) == query.size(1) && attention_out.size(2) == 512 &&
      attention_out.scalar_type() == query.scalar_type(),
      "attention_out must be caller-owned [T,H,512] with query dtype");
  TORCH_CHECK(std::isfinite(scale_value), "scale_value must be finite");
  for (const auto* tensor : {&query, &hbm_kv_bytes, &dram_kv_bytes, &hbm_block_table, &dram_block_table, &sparse_and_tail_slots, &sparse_and_tail_src_ids, &per_query_miss_counts, &actual_seq_lengths_query, &resident_seq_lengths, &copy_src_ids, &copy_dst_slots, &copy_counts, &attention_out}) {
    TORCH_CHECK(tensor->device() == query.device() && tensor->is_contiguous(),
        "fused_copy_sfa_c8 tensors must be contiguous on one device");
  }
}
void FusedCopySfaC8(const at::Tensor& query,
    const at::Tensor& hbm_kv_bytes,
    const at::Tensor& dram_kv_bytes,
    const at::Tensor& hbm_block_table,
    const at::Tensor& dram_block_table,
    const at::Tensor& sparse_and_tail_slots,
    const at::Tensor& sparse_and_tail_src_ids,
    const at::Tensor& per_query_miss_counts,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& resident_seq_lengths,
    const at::Tensor& copy_src_ids,
    const at::Tensor& copy_dst_slots,
    const at::Tensor& copy_counts,
    double scale_value, const at::Tensor& attention_out) {
  Check(query, hbm_kv_bytes, dram_kv_bytes, hbm_block_table, dram_block_table, sparse_and_tail_slots, sparse_and_tail_src_ids, per_query_miss_counts, actual_seq_lengths_query, resident_seq_lengths, copy_src_ids, copy_dst_slots, copy_counts, scale_value, attention_out);
  TORCH_CHECK(query.device().is_privateuseone(), "fused_copy_sfa_c8 requires NPU");
  auto keepalive = std::make_tuple(query, hbm_kv_bytes, dram_kv_bytes, hbm_block_table, dram_block_table, sparse_and_tail_slots, sparse_and_tail_src_ids, per_query_miss_counts, actual_seq_lengths_query, resident_seq_lengths, copy_src_ids, copy_dst_slots, copy_counts, attention_out);
  EXEC_NPU_CMD_ORDERED(aclnnVllmA5FusedCopySfaC8, keepalive,
      query,
      hbm_kv_bytes,
      dram_kv_bytes,
      hbm_block_table,
      dram_block_table,
      sparse_and_tail_slots,
      sparse_and_tail_src_ids,
      per_query_miss_counts,
      actual_seq_lengths_query,
      resident_seq_lengths,
      copy_src_ids,
      copy_dst_slots,
      copy_counts, scale_value, attention_out);
}
}
TORCH_LIBRARY_IMPL(custom, PrivateUse1, m) {
  m.impl("a5_reference_fused_copy_sfa_c8", &FusedCopySfaC8);
}
TORCH_LIBRARY_IMPL(custom, Meta, m) {
  m.impl("a5_reference_fused_copy_sfa_c8", &Check);
}
