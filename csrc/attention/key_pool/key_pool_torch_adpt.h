// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.

#ifndef VLLM_ASCEND_KEY_POOL_TORCH_ADPT_H
#define VLLM_ASCEND_KEY_POOL_TORCH_ADPT_H

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <tuple>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline std::tuple<at::Tensor> ConstructKeyPoolOutput(const at::Tensor& hidden_states, const at::Tensor& wk,
                                                     const at::Tensor& cache_block_table, int64_t cmp_ratio) {
  TORCH_CHECK(wk.dim() == 2, "wk must be rank-2, but got ", wk.dim());
  TORCH_CHECK(hidden_states.dim() == 2 || hidden_states.dim() == 3, "hidden_states must be rank-2 or rank-3, but got ",
              hidden_states.dim());
  TORCH_CHECK(cache_block_table.dim() == 2, "cache_block_table must be rank-2, but got ", cache_block_table.dim());
  TORCH_CHECK(cmp_ratio > 0, "cmp_ratio must be positive, but got ", cmp_ratio);

  at::SmallVector<int64_t, 8> output_shape;
  if (hidden_states.dim() == 3) {
    const int64_t pooled_seq = (hidden_states.size(1) + cmp_ratio - 1) / cmp_ratio;
    output_shape = {hidden_states.size(0), pooled_seq, wk.size(0)};
  } else {
    const int64_t capacity =
        std::min(hidden_states.size(0), hidden_states.size(0) / cmp_ratio + cache_block_table.size(0));
    output_shape = {capacity, wk.size(0)};
  }
  return {at::empty(output_shape, hidden_states.options())};
}

inline std::tuple<at::Tensor> npu_key_pool(const at::Tensor& hidden_states, const at::Tensor& wk,
                                           const at::Tensor& gate_weight, const at::Tensor& ape,
                                           at::Tensor& state_cache, const at::Tensor& cache_block_table,
                                           const at::Tensor& start_pos, const c10::optional<at::Tensor>& norm_weight,
                                           const c10::optional<at::Tensor>& norm_bias,
                                           const c10::optional<at::Tensor>& cos, const c10::optional<at::Tensor>& sin,
                                           const c10::optional<at::Tensor>& cu_seqlens,
                                           const c10::optional<at::Tensor>& seqused, int64_t cmp_ratio, double norm_eps,
                                           int64_t rotary_mode) {
  TORCH_CHECK(hidden_states.defined() && wk.defined() && gate_weight.defined() && ape.defined() &&
                  state_cache.defined() && cache_block_table.defined() && start_pos.defined(),
              "key_pool required inputs must be defined");
  TORCH_CHECK(hidden_states.device().is_privateuseone(), "key_pool expects NPU inputs");
  TORCH_CHECK(
      wk.scalar_type() == hidden_states.scalar_type() && gate_weight.scalar_type() == hidden_states.scalar_type(),
      "hidden_states, wk and gate_weight must have the same dtype");
  TORCH_CHECK(state_cache.scalar_type() == at::kFloat, "state_cache must be FP32");
  TORCH_CHECK(ape.scalar_type() == at::kFloat, "ape must be FP32");
  TORCH_CHECK(cache_block_table.scalar_type() == at::kInt && start_pos.scalar_type() == at::kInt,
              "cache_block_table and start_pos must be INT32");
  TORCH_CHECK(state_cache.dim() == 3, "state_cache must be rank-3, but got ", state_cache.dim());
  TORCH_CHECK(state_cache.size(2) == 2 * wk.size(0), "state_cache last dimension must be 2 * wk.size(0)");
  TORCH_CHECK(norm_weight.has_value() == norm_bias.has_value(), "norm_weight and norm_bias must be provided as a pair");
  if (norm_weight.has_value()) {
    TORCH_CHECK(norm_weight->scalar_type() == at::kFloat && norm_bias->scalar_type() == at::kFloat,
                "norm_weight and norm_bias must be FP32");
  }
  TORCH_CHECK(norm_eps > 0.0, "norm_eps must be positive");
  TORCH_CHECK(cos.has_value() == sin.has_value(), "cos and sin must be provided as a pair");
  TORCH_CHECK(!cos.has_value(), "key_pool RoPE is not implemented in this stage");
  TORCH_CHECK((hidden_states.dim() == 2) == cu_seqlens.has_value(), "cu_seqlens is required for TH and absent for BSH");
  TORCH_CHECK(!seqused.has_value(), "seqused is reserved and must be absent in this stage");
  if (cu_seqlens.has_value()) {
    TORCH_CHECK(cu_seqlens->scalar_type() == at::kInt && cu_seqlens->dim() == 1, "cu_seqlens must be INT32 rank-1");
    TORCH_CHECK(cu_seqlens->size(0) == cache_block_table.size(0) + 1, "cu_seqlens must have shape [B + 1]");
  }

  at::Tensor pooled_key = std::get<0>(ConstructKeyPoolOutput(hidden_states, wk, cache_block_table, cmp_ratio));
  const int64_t state_cache_stride_dim0 = state_cache.stride(0);
  EXEC_NPU_CMD(aclnnKeyPool, hidden_states, wk, gate_weight, ape, state_cache, cache_block_table, start_pos,
               norm_weight, norm_bias, cos, sin, cu_seqlens, seqused, cmp_ratio, norm_eps, rotary_mode,
               state_cache_stride_dim0, pooled_key);
  return {pooled_key};
}

}  // namespace vllm_ascend

#endif
