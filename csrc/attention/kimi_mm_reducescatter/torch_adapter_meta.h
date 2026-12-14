// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <optional>
#include <string>

#include "op_kernel/kimi_mm_reducescatter_tiling_data.h"

namespace vllm_ascend {
inline std::optional<at::Tensor> kimi_mm_reducescatter_meta(
    const at::Tensor& weight, const std::string&, const std::optional<at::Tensor>& input,
    std::optional<at::Tensor> out, int64_t, int64_t groupSize)
{
    // An opaque communicator name cannot describe a FakeTensor group.
    // The model's opportunistic call keeps its compiled fallback.
    if (!input || (groupSize != 2 && groupSize != 4 && groupSize != 8) ||
        input->dim() != 2 || input->size(0) <= 0 ||
        input->scalar_type() != at::kBFloat16 || !input->is_contiguous() ||
        weight.dim() != 2 || weight.scalar_type() != at::kBFloat16) {
        return std::nullopt;
    }
    const auto m = input->size(0);
    const auto k = input->size(1);
    if ((m % groupSize != 0 && (groupSize != 8 || m <= kKimiTileRows)) ||
        (k != kKimiLocalInputSize && k != kKimiFullInputSize / groupSize) ||
        !((weight.size(0) == kKimiHiddenSize && weight.size(1) == k) ||
          (weight.size(0) == k && weight.size(1) == kKimiHiddenSize))) {
        return std::nullopt;
    }
    const auto rows = (m - 1) / groupSize + 1;
    if (!out) {
        return at::empty({rows, kKimiHiddenSize}, input->options());
    }
    if (out->dim() != 2 || out->size(0) > rows || out->size(1) != kKimiHiddenSize ||
        out->scalar_type() != at::kBFloat16 || !out->is_contiguous() ||
        out->is_alias_of(*input) || out->is_alias_of(weight)) {
        return std::nullopt;
    }
    return out;
}
}  // namespace vllm_ascend
