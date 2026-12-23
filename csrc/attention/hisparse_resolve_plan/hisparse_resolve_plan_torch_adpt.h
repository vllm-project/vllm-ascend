// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>

namespace vllm_ascend::hisparse {

// Fused residency planning preserves the logical TopK column order for physical IDs, but
// publishes a separately packed attention view. Both are caller-owned.
inline void resolve_plan(const at::Tensor& logical, const at::Tensor& starts, const at::Tensor& states,
                            const at::Tensor& source, const at::Tensor& resident, const at::Tensor& hot,
                            const at::Tensor& valid_rows, const std::optional<at::Tensor>& lengths,
                            const std::optional<at::Tensor>& write_slots, const at::Tensor& request_ids,
                            const at::Tensor& tags, const at::Tensor& shadow, const at::Tensor& lru,
                            const at::Tensor& physical, const at::Tensor& attention, const at::Tensor& swap_host,
                            const at::Tensor& swap_device, const at::Tensor& swap_counts, const at::Tensor& stats,
                            int64_t host_rows, int64_t hot_rows, int64_t attention_block_stride, int64_t requests,
                            const at::Tensor& exchange, int64_t team_size,
                            const std::optional<at::Tensor>& refill_plan) {
  const auto device = logical.device();
  for (const auto* matrix : {&logical, &source, &resident, &hot, &attention}) {
    TORCH_CHECK(matrix->device() == device && matrix->scalar_type() == at::kInt && matrix->dim() == 2 &&
                    matrix->stride(1) == 1 && matrix->stride(0) >= matrix->size(1),
                "HiSparse resolve plan requires int32 matrix views with contiguous columns on one NPU");
  }
  auto check = [device](const at::Tensor& tensor, at::ScalarType dtype) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous(),
                "Expected contiguous HiSparse resolve plan buffer of type ", dtype, " on ", device);
  };
  for (const auto* tensor : {&starts, &states, &valid_rows, &request_ids, &tags, &shadow, &physical, &swap_host,
                             &swap_device, &swap_counts, &exchange}) {
    check(*tensor, at::kInt);
  }
  if (refill_plan) {
    check(*refill_plan, at::kInt);
    TORCH_CHECK(refill_plan->dim() == 2 && refill_plan->size(0) == logical.size(0) &&
                    refill_plan->size(1) == logical.size(1) + 8 && host_rows <= INT32_MAX - 1,
                "Expected one packed C8 refill plan per query with signed Host indices");
  }
  // A single unused word selects the legacy Gather path.
  const auto plan = refill_plan ? *refill_plan : at::empty({1}, logical.options());
  check(lru, at::kShort);
  check(stats, at::kLong);
  TORCH_CHECK(team_size == 2 || team_size == 4, "HiSparse resolve plan requires team_size 2 or 4");
  TORCH_CHECK(tags.dim() == 2 && tags.sizes() == shadow.sizes() && tags.sizes() == lru.sizes() &&
                  tags.size(1) >= 4096 && tags.size(1) <= 16384 && tags.size(1) % 2048 == 0,
              "HiSparse resolve plan requires matching Hot state with 4K-16K slots in steps of 2K");
  TORCH_CHECK(exchange.dim() == 1 && exchange.numel() >= requests * team_size * (16 + 2 * (tags.size(1) / 32)),
              "Expected a contiguous int32 exchange buffer for all participating AIVs");
  // SFA's HMA stride includes padding between pages of the same layer.
  // Check the largest mapped row before narrowing its index to int32.
  constexpr int64_t page = 128;
  TORCH_CHECK(hot_rows >= page && hot_rows <= INT32_MAX && hot_rows % page == 0 && attention_block_stride >= page &&
                  attention_block_stride <= INT32_MAX &&
                  (hot_rows / page - 1) * attention_block_stride + page - 1 <= INT32_MAX,
              "HiSparse resolve plan requires int32-addressable attention rows");
  TORCH_CHECK(physical.sizes() == logical.sizes() && attention.sizes() == logical.sizes() &&
                  swap_host.sizes() == logical.sizes() && swap_device.sizes() == logical.sizes() &&
                  swap_counts.dim() == 1 && swap_counts.size(0) == logical.size(0) && stats.dim() == 1 &&
                  stats.size(0) == 2,
              "HiSparse resolve plan requires TopK-shaped indices, one swap count per row and two stats");
  TORCH_CHECK(lengths.has_value() == write_slots.has_value(), "Provide both sequence lengths and write slots");
  if (write_slots) {
    check(*lengths, at::kInt);
    check(*write_slots, write_slots->scalar_type() == at::kLong ? at::kLong : at::kInt);
  }

  // Pass leading strides explicitly so views of padded rows need no copies.
  const at::Tensor lengths_t = lengths.value_or(at::Tensor());
  const at::Tensor slots_t = write_slots.value_or(at::Tensor());
  const int64_t logical_stride = logical.stride(0);
  const int64_t source_stride = source.stride(0);
  const int64_t resident_stride = resident.stride(0);
  const int64_t hot_stride = hot.stride(0);
  const int64_t attention_stride = attention.stride(0);
  EXEC_NPU_CMD(aclnnHisparseResolvePlan, logical, starts, states, source, resident, hot, valid_rows, lengths_t,
               slots_t, request_ids, host_rows, hot_rows, attention_block_stride, requests, logical_stride,
               source_stride, resident_stride, hot_stride, attention_stride, team_size, tags, shadow, lru, physical,
               attention, swap_host, swap_device, swap_counts, stats, exchange, plan);
}
}  // namespace vllm_ascend::hisparse
