// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../attn_res_fwd/attn_res_fwd_common.h"
#include "attn_res_fwd_with_expert_add_check.h"

namespace vllm_ascend {
std::tuple<at::Tensor, at::Tensor> attn_res_fwd_with_expert_add(
    const at::Tensor& prefix, const at::Tensor& shared, const at::Tensor& routed,
    at::Tensor blocks, const at::Tensor& proj, const at::Tensor& norm,
    double eps, int64_t valid, const c10::optional<at::Tensor>& output_norm,
    double output_eps, int64_t write_idx, bool optimize_prefill)
{
    return detail::attn_res_fwd_impl(
        prefix, shared, blocks, proj, norm, eps, valid, output_norm, output_eps, write_idx,
        "attn_res_fwd_with_expert_add",
        [&] {
            detail::check_attn_res_expert_addend(prefix, routed);
            TORCH_CHECK(write_idx < 0 || !blocks.is_alias_of(routed),
                        "attn_res_fwd_with_expert_add: writable bank must not alias routed output");
        },
        [&](const at::Tensor& add_input, const at::Tensor& output_norm_input, int64_t bank_token_stride,
            double fused_output_eps, bool, at::Tensor& output, at::Tensor& raw_prefix) {
            EXEC_NPU_CMD(aclnnAttnResFwdWithExpertAdd, prefix, blocks, proj, norm,
                add_input, output_norm_input, routed, eps, valid, bank_token_stride, write_idx,
                fused_output_eps, optimize_prefill, output, raw_prefix);
            return std::tuple{output, raw_prefix};
        });
}

} // namespace vllm_ascend
