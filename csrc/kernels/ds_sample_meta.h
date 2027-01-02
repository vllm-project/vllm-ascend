// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <tuple>

namespace vllm_ascend::meta {
inline std::tuple<at::Tensor, at::Tensor> ds_sample_output_meta(const at::Tensor& logits, bool out_int64) {
  const auto batch = logits.sym_size(0);
  return {
      at::empty_symint({batch}, logits.options().dtype(out_int64 ? at::kLong : at::kInt)),
      at::empty_symint({batch}, logits.options().dtype(at::kFloat)),
  };
}
}  // namespace vllm_ascend::meta
