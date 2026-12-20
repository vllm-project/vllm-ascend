// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include "../../aclnn_torch_adapter/hisparse_op_api.h"

#include "op_host/qlih_shapes.h"
#include "../hisparse_fused_quant_lightning_indexer_manage/hisparse_fused_quant_lightning_indexer_manage_torch_adpt.h"

namespace hisparse_split {

inline void check_tensor(const at::Tensor& tensor, const c10::Device& device,
                         at::IntArrayRef shape, const char* name,
                         at::ScalarType dtype = at::kInt) {
  TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype &&
                  tensor.is_contiguous() && tensor.sizes() == shape,
              name, " must be contiguous ", dtype, " ", shape, " on ", device, ".");
}

// Neither dispatch path reads device data. The worker validates logical row
// lengths and epochs, including when running under graph capture.
inline void check_state(const c10::Device& device, int64_t batch, int64_t pool,
                        int64_t capacity, const at::Tensor& snapshot,
                        const at::Tensor& score_keys, const at::Tensor& used_slot_bitmap,
                        const at::Tensor& row_state, const at::Tensor& evict_slots,
                        const at::Tensor& evict_counts, int64_t stage) {
  TORCH_CHECK(device.is_privateuseone() || device.is_meta(),
              "QLIH and FE require NPU or Meta tensors.");
  TORCH_CHECK(stage >= 0 && stage <= 2, "stage must be 0, 1 or 2.");
  TORCH_CHECK(batch > 0 && batch <= INT32_MAX / qlih::MAX_ROUTES &&
                  pool > 0 && pool <= INT32_MAX && capacity > 0 &&
                  capacity <= qlih::MAX_SOURCE && capacity % qlih::BLOCK_SIZE == 0,
              "Invalid batch, pool size or source capacity.");
  TORCH_CHECK(used_slot_bitmap.dim() == 2 && used_slot_bitmap.size(1) > 0 &&
                  used_slot_bitmap.size(1) <= qlih::MAX_PLAN / 32,
              "used_slot_bitmap must have between 1 and 1024 words per row.");
  check_tensor(used_slot_bitmap, device, {pool, used_slot_bitmap.size(1)}, "used_slot_bitmap");
  check_tensor(snapshot, device, {batch, 8}, "snapshot");
  check_tensor(score_keys, device, {batch, qlih::MAX_ROUTES, capacity},
               "score_keys", at::ScalarType::UInt16);
  check_tensor(row_state, device, {pool, 4}, "row_state");
  check_tensor(evict_slots, device, {pool, 1024}, "evict_slots");
  check_tensor(evict_counts, device, {pool}, "evict_counts");
}

template <bool Meta>
void hit(const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
         const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
         const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
         int64_t kv_block_size, int64_t resident_hot_block_null_value,
         const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
         const at::Tensor& actual_seq_lengths_query, const at::Tensor& actual_seq_lengths_key,
         const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
         const at::Tensor& req_pool_entries, const at::Tensor& cache_slots_pool,
         const at::Tensor& req_epochs, const at::Tensor& row_state,
         const at::Tensor& evict_slots, const at::Tensor& evict_counts,
         at::Tensor used_slot_bitmap, at::Tensor score_keys, at::Tensor snapshot,
         at::Tensor topk_src_ids, at::Tensor topk_dst_slots, at::Tensor topk_miss_counts,
         at::Tensor miss_src_ids, at::Tensor miss_dst_slots, at::Tensor miss_counts,
         int64_t stage, const std::optional<at::Tensor>& slot_src_pool) {
  // Share QLIM's per-architecture dtype, layout and stride validation.
#ifndef VLLM_HISPARSE_LIM_ARCH35
  [[maybe_unused]] const auto strides =
#endif
  vllm_ascend::check_hisparse_fused_quant_lightning_indexer_manage(
      index_weights, query_dequant_scale, query, index_key_dequant_scale,
      index_key_cache, index_block_table, kv_block_size, resident_hot_block_null_value,
      resident_block_table, hot_block_table, actual_seq_lengths_query, actual_seq_lengths_key,
      num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
  const auto device = query.device();
  const auto batch = index_block_table.size(0);
#ifndef VLLM_HISPARSE_LIM_ARCH35
  TORCH_CHECK(stage == 0, "A3 INT8 QLIH supports only stage=0 (full selection and allocation).");
  TORCH_CHECK(cache_slots_pool.size(1) <= 32LL * qlih::ARCH22_PAGE_WORDS * kv_block_size,
              "A3 QLIH supports at most 65536 logical KV pages per request.");
#endif
  check_state(device, batch, cache_slots_pool.size(0), cache_slots_pool.size(1),
              snapshot, score_keys, used_slot_bitmap, row_state, evict_slots, evict_counts, stage);
  TORCH_CHECK(query.size(0) <= batch * qlih::MAX_ROUTES, "QLIH supports up to four queries per row.");
  // vLLM passes a pool-indexed vector with one extra scratch row. The
  // standalone interface accepts a batch-indexed vector of exactly B entries.
  const auto pool = cache_slots_pool.size(0);
  check_tensor(req_epochs, device, {pool > batch && req_epochs.numel() == pool ? pool : batch}, "req_epochs");
  if (slot_src_pool) {
    check_tensor(*slot_src_pool, device,
                 {cache_slots_pool.size(0), used_slot_bitmap.size(1) * 32}, "slot_src_pool");
  }
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    // The fixed ACLNN signature uses the read-only [P,4] state as a marker
    // for legacy calls. Every actual reverse map has at least 32 columns.
    const auto& reverse_input = slot_src_pool ? *slot_src_pool : row_state;
    auto keepalive = std::make_tuple(
        index_weights, query_dequant_scale, query, index_key_dequant_scale,
        index_key_cache, index_block_table, resident_block_table, hot_block_table,
        actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows, is_first_fill,
        req_pool_entries, cache_slots_pool, req_epochs, row_state, evict_slots,
        evict_counts, used_slot_bitmap, reverse_input, score_keys, snapshot, topk_src_ids,
        topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
#ifdef VLLM_HISPARSE_LIM_ARCH35
    const int64_t key_stride = index_key_cache.stride(0);
    const int64_t scale_stride = index_key_dequant_scale.stride(0);
    const int64_t weight_stride = index_weights.stride(0);
#else
    const int64_t key_stride = strides.key;
    const int64_t scale_stride = strides.scale;
    const int64_t weight_stride = index_weights.size(1);
#endif
    // Previous usage is read before overwriting the same bitmap. No other
    // persistent state is modified until FE consumes this step's plan.
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparseFusedQuantLightningIndexerHit");
    launch(keepalive,
        index_weights, query_dequant_scale, query, index_key_dequant_scale,
        index_key_cache, index_block_table, resident_block_table, hot_block_table,
        actual_seq_lengths_query, actual_seq_lengths_key, num_valid_rows, is_first_fill,
        req_pool_entries, cache_slots_pool, req_epochs, row_state, evict_slots,
        evict_counts, used_slot_bitmap, reverse_input, kv_block_size, resident_hot_block_null_value,
        key_stride, scale_stride, weight_stride, stage,
        used_slot_bitmap, score_keys, snapshot, topk_src_ids, topk_dst_slots,
        topk_miss_counts, miss_src_ids, miss_dst_slots, miss_counts);
  }
}

template <bool Meta>
void find_evict(const at::Tensor& snapshot, const at::Tensor& score_keys,
                const at::Tensor& used_slot_bitmap, const at::Tensor& miss_src_ids,
                const at::Tensor& miss_dst_slots, const at::Tensor& miss_counts,
                at::Tensor cache_slots_pool, at::Tensor slot_src_pool,
                at::Tensor row_state, at::Tensor evict_slots, at::Tensor evict_counts,
                int64_t stage) {
  TORCH_CHECK(snapshot.dim() == 2 && cache_slots_pool.dim() == 2,
              "snapshot and cache_slots_pool must have rank two.");
  const auto device = snapshot.device();
  const auto batch = snapshot.size(0);
  const auto pool = cache_slots_pool.size(0);
  const auto capacity = cache_slots_pool.size(1);
  check_state(device, batch, pool, capacity, snapshot, score_keys,
              used_slot_bitmap, row_state, evict_slots, evict_counts, stage);
  check_tensor(cache_slots_pool, device, {pool, capacity}, "cache_slots_pool");
  check_tensor(slot_src_pool, device, {pool, used_slot_bitmap.size(1) * 32}, "slot_src_pool");
  check_tensor(miss_src_ids, device, {batch, qlih::MAX_PLAN}, "miss_src_ids");
  check_tensor(miss_dst_slots, device, {batch, qlih::MAX_PLAN}, "miss_dst_slots");
  check_tensor(miss_counts, device, {batch}, "miss_counts");
  if constexpr (!Meta) {
    c10_npu::NPUGuard guard(device);
    auto keepalive = std::make_tuple(
        snapshot, score_keys, used_slot_bitmap, miss_src_ids, miss_dst_slots,
        miss_counts, cache_slots_pool, slot_src_pool, row_state, evict_slots, evict_counts);
    static const vllm_ascend::hisparse::OrderedOp launch("aclnnHisparseFindEvict");
    launch(keepalive,
        snapshot, score_keys, used_slot_bitmap, miss_src_ids, miss_dst_slots,
        miss_counts, cache_slots_pool, slot_src_pool, row_state, evict_slots, evict_counts, stage);
  }
}

}  // namespace hisparse_split

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "hisparse_fused_quant_lightning_indexer_hit(Tensor index_weights,"
      " Tensor query_dequant_scale, Tensor query,"
      " Tensor index_key_dequant_scale, Tensor index_key_cache,"
      " Tensor index_block_table, int kv_block_size, int resident_hot_block_null_value,"
      " Tensor resident_block_table, Tensor hot_block_table, Tensor actual_seq_lengths_query,"
      " Tensor actual_seq_lengths_key, Tensor num_valid_rows, Tensor is_first_fill,"
      " Tensor req_pool_entries, Tensor cache_slots_pool, Tensor req_epochs,"
      " Tensor row_state, Tensor evict_slots, Tensor evict_counts,"
      " Tensor(a!) used_slot_bitmap, Tensor(b!) score_keys, Tensor(c!) snapshot,"
      " Tensor(d!) topk_src_ids, Tensor(e!) topk_dst_slots, Tensor(f!) topk_miss_counts,"
      " Tensor(g!) miss_src_ids, Tensor(h!) miss_dst_slots, Tensor(i!) miss_counts,"
      " int stage=0, Tensor? slot_src_pool=None) -> ()");
  ops.def(
      "hisparse_find_evict(Tensor snapshot, Tensor score_keys, Tensor used_slot_bitmap,"
      " Tensor miss_src_ids, Tensor miss_dst_slots, Tensor miss_counts,"
      " Tensor(a!) cache_slots_pool, Tensor(b!) slot_src_pool, Tensor(c!) row_state,"
      " Tensor(d!) evict_slots, Tensor(e!) evict_counts, int stage=0) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
  ops.impl("hisparse_fused_quant_lightning_indexer_hit", &hisparse_split::hit<false>);
  ops.impl("hisparse_find_evict", &hisparse_split::find_evict<false>);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
  ops.impl("hisparse_fused_quant_lightning_indexer_hit", &hisparse_split::hit<true>);
  ops.impl("hisparse_find_evict", &hisparse_split::find_evict<true>);
}
