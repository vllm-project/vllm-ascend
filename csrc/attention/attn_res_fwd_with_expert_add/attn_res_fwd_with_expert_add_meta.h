// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <tuple>

#include "attn_res_fwd_with_expert_add_check.h"

namespace vllm_ascend::meta {
inline std::tuple<at::Tensor, at::Tensor> attn_res_fwd_with_expert_add_meta(
    const at::Tensor& prefix, const at::Tensor& shared, const at::Tensor& routed,
    at::Tensor blocks, const at::Tensor&, const at::Tensor&,
    double, int64_t, const c10::optional<at::Tensor>&,
    double, int64_t, bool)
{
    detail::check_attn_res_expert_addend(prefix, shared);
    detail::check_attn_res_expert_addend(prefix, routed);
    TORCH_CHECK(prefix.scalar_type() == at::kBFloat16 && prefix.is_contiguous() &&
                blocks.dim() == 3 && blocks.sym_size(0) == prefix.sym_size(0) &&
                blocks.sym_size(2) == prefix.sym_size(1) &&
                blocks.scalar_type() == at::kBFloat16 && blocks.device() == prefix.device(),
                "attn_res_fwd_with_expert_add: invalid prefix/bank shape, dtype or device");
    return {at::empty_symint(prefix.sym_sizes(), prefix.options()),
            at::empty_symint(prefix.sym_sizes(), prefix.options())};
}
} // namespace vllm_ascend::meta
