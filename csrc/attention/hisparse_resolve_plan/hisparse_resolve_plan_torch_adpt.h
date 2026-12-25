// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <acl/acl_base_rt.h>
#include <tiling/platform/platform_ascendc.h>
#include <algorithm>
#include <cstdint>
#include <optional>

namespace vllm_ascend::hisparse {

// Fused residency planning restores the logical TopK priority order ([GT | EQ | -1])
// for both physical IDs and the strided attention view. All outputs are caller-owned.
inline void resolve_plan(const at::Tensor& logical, const at::Tensor& starts, const at::Tensor& states,
                         const at::Tensor& source, const at::Tensor& resident, const at::Tensor& hot,
                         const at::Tensor& valid_rows, const std::optional<at::Tensor>& lengths,
                         const std::optional<at::Tensor>& write_slots, const at::Tensor& request_ids,
                         const at::Tensor& tags, const at::Tensor& shadow, const at::Tensor& lru,
                         const at::Tensor& physical, const std::optional<at::Tensor>& attention,
                         const std::optional<at::Tensor>& swap_host, const std::optional<at::Tensor>& swap_device,
                         const std::optional<at::Tensor>& swap_counts, const std::optional<at::Tensor>& stats,
                         int64_t host_rows, int64_t hot_rows, int64_t attention_block_stride, int64_t requests,
                         const at::Tensor& exchange, int64_t team_size,
                         const std::optional<at::Tensor>& refill_plan, const std::optional<at::Tensor>& errors,
                         int64_t max_union_rows, int64_t resident_null_block) {
  const auto device = logical.device();
  auto check_matrix = [device](const at::Tensor& matrix) {
    TORCH_CHECK(matrix.device() == device && matrix.scalar_type() == at::kInt && matrix.dim() == 2 &&
                    matrix.stride(1) == 1 && matrix.stride(0) >= matrix.size(1),
                "HiSparse resolve plan requires int32 matrix views with contiguous columns on one NPU");
  };
  for (const auto* matrix : {&logical, &source, &resident, &hot}) {
    check_matrix(*matrix);
  }
  if (attention) {
    check_matrix(*attention);
    TORCH_CHECK(attention->sizes() == logical.sizes(), "Attention view must match logical TopK shape");
  }
  auto check = [device](const at::Tensor& tensor, at::ScalarType dtype) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous(),
                "Expected contiguous HiSparse resolve plan buffer of type ", dtype, " on ", device);
  };
  for (const auto* tensor : {&starts, &states, &valid_rows, &request_ids, &tags, &shadow, &physical, &exchange}) {
    check(*tensor, at::kInt);
  }
  const bool has_swap = swap_host.has_value();
  TORCH_CHECK(has_swap == swap_device.has_value() && has_swap == swap_counts.has_value(),
              "All three compact HiSparse swap outputs must be provided together");
  if (has_swap) {
    check(*swap_host, at::kInt);
    check(*swap_device, at::kInt);
    check(*swap_counts, at::kInt);
    TORCH_CHECK(swap_host->sizes() == logical.sizes() && swap_device->sizes() == logical.sizes() &&
                    swap_counts->dim() == 1 && swap_counts->size(0) == logical.size(0),
                "HiSparse swap outputs must match TopK rows");
  }
  if (stats) {
    check(*stats, at::kLong);
    TORCH_CHECK(stats->dim() == 1 && stats->size(0) == 2, "HiSparse stats must have shape [2]");
  }
  if (errors) {
    check(*errors, at::kInt);
    TORCH_CHECK(errors->dim() == 2 && errors->size(0) == logical.size(0) && errors->size(1) == 8,
                "HiSparse errors buffer must have shape [rows, 8]");
  }
  if (refill_plan) {
    check(*refill_plan, at::kInt);
    TORCH_CHECK(attention.has_value() && refill_plan->dim() == 2 && refill_plan->size(0) == logical.size(0) &&
                    refill_plan->size(1) == logical.size(1) + 8 && host_rows <= INT32_MAX - 1,
                "Expected an attention view and one packed C8 refill plan per query with signed Host indices");
  }
  check(lru, at::kShort);
  TORCH_CHECK(requests > 0 && requests <= INT32_MAX, "HiSparse resolve plan requires a positive int32 request count");
  TORCH_CHECK(team_size == 2 || team_size == 4, "HiSparse resolve plan requires team_size 2 or 4");
  TORCH_CHECK(tags.dim() == 2 && tags.sizes() == shadow.sizes() && tags.sizes() == lru.sizes() &&
                  tags.size(1) >= 4096 && tags.size(1) <= 16384 && tags.size(1) % 2048 == 0,
              "HiSparse resolve plan requires matching Hot state with 4K-16K slots in steps of 2K");
  TORCH_CHECK(max_union_rows >= logical.size(1) && max_union_rows <= tags.size(1),
              "HiSparse resolve plan requires TopK <= max_union_rows <= Hot capacity");
  constexpr int64_t kMaxFallbackTokensPerBlock = 32768;
  auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
  TORCH_CHECK(platform != nullptr, "HiSparse resolve plan failed to query the target platform");
  const int64_t cores = static_cast<int64_t>(platform->GetCoreNumAiv());
  TORCH_CHECK(cores >= team_size, "HiSparse resolve plan requires at least team_size AIV cores");
  const int64_t blocks = std::min<int64_t>(requests, cores / team_size) * team_size;
  const int64_t min_exchange =
      requests * team_size * (16 + 2 * (tags.size(1) / 32)) + blocks * kMaxFallbackTokensPerBlock;
  TORCH_CHECK(exchange.dim() == 1 && exchange.numel() >= min_exchange,
              "Expected a contiguous int32 exchange buffer for participating AIVs and fallback tokens");
  // SFA's HMA stride includes padding between pages of the same layer.
  // Check the largest mapped row before narrowing its index to int32.
  constexpr int64_t page = 128;
  TORCH_CHECK(hot_rows >= page && hot_rows <= INT32_MAX && hot_rows % page == 0 && attention_block_stride >= page &&
                  attention_block_stride <= INT32_MAX &&
                  (hot_rows / page - 1) * attention_block_stride + page - 1 <= INT32_MAX,
              "HiSparse resolve plan requires int32-addressable attention rows");
  TORCH_CHECK(physical.sizes() == logical.sizes(), "Physical output must match logical TopK shape");
  TORCH_CHECK(lengths.has_value() == write_slots.has_value(), "Provide both sequence lengths and write slots");
  if (write_slots) {
    check(*lengths, at::kInt);
    check(*write_slots, write_slots->scalar_type() == at::kLong ? at::kLong : at::kInt);
  }

  // Pass leading strides explicitly so views of padded rows need no copies.
  const at::Tensor lengths_t = lengths.value_or(at::Tensor());
  const at::Tensor slots_t = write_slots.value_or(at::Tensor());
  const at::Tensor attention_t = attention.value_or(at::Tensor());
  const at::Tensor swap_host_t = swap_host.value_or(at::Tensor());
  const at::Tensor swap_device_t = swap_device.value_or(at::Tensor());
  const at::Tensor swap_counts_t = swap_counts.value_or(at::Tensor());
  const at::Tensor stats_t = stats.value_or(at::Tensor());
  const at::Tensor plan_t = refill_plan.value_or(at::Tensor());
  const at::Tensor errors_t = errors.value_or(at::Tensor());
  const int64_t logical_stride = logical.stride(0);
  const int64_t source_stride = source.stride(0);
  const int64_t resident_stride = resident.stride(0);
  const int64_t hot_stride = hot.stride(0);
  const int64_t attention_stride = attention ? attention->stride(0) : logical.size(1);
  EXEC_NPU_CMD(aclnnHisparseResolvePlan, logical, starts, states, source, resident, hot, valid_rows, lengths_t,
               slots_t, request_ids, host_rows, hot_rows, attention_block_stride, requests, logical_stride,
               source_stride, resident_stride, hot_stride, attention_stride, team_size, max_union_rows,
               resident_null_block, tags, shadow, lru, physical, attention_t, swap_host_t, swap_device_t, swap_counts_t,
               stats_t, exchange, plan_t, errors_t);
}
}  // namespace vllm_ascend::hisparse
