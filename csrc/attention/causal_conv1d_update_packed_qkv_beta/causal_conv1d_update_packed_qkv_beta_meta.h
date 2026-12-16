// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <tuple>
#include "op_kernel/packed_conv1d_tiling_data.h"

namespace vllm_ascend::meta {
using at::Tensor;

inline std::tuple<Tensor, Tensor> causal_conv1d_update_packed_qkv_beta_meta(
    const Tensor& received, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t)
{
    const auto capacity = received.sym_size(1);
    return {
        at::empty_symint({capacity, kda_packed_conv::kChannels}, received.options()),
        at::empty_symint({1, capacity, kda_packed_conv::kHeads}, received.options()),
    };
}
}  // namespace vllm_ascend::meta
