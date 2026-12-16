// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>

namespace vllm_ascend::detail {

inline void check_attn_res_expert_addend(const at::Tensor& prefix, const at::Tensor& addend)
{
    TORCH_CHECK(prefix.dim() == 2 && prefix.sym_sizes() == addend.sym_sizes() &&
                addend.scalar_type() == at::kBFloat16 && addend.device() == prefix.device() &&
                addend.is_contiguous(), "attn_res_fwd_with_expert_add: invalid expert addend");
}

} // namespace vllm_ascend::detail
