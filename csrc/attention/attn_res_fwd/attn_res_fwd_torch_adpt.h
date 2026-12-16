// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "attn_res_fwd_common.h"

namespace vllm_ascend {
std::tuple<at::Tensor, at::Tensor, at::Tensor> attn_res_fwd(
    const at::Tensor& prefix, const c10::optional<at::Tensor>& addend,
    at::Tensor blocks, const at::Tensor& proj, const at::Tensor& norm,
    double eps, int64_t valid, const c10::optional<at::Tensor>& output_norm,
    double output_eps, int64_t write_idx, bool save_materialized, bool mix,
    bool optimize_prefill)
{
    return detail::attn_res_fwd_impl(
        prefix, addend, blocks, proj, norm, eps, valid, output_norm, output_eps, write_idx, "attn_res_fwd",
        [] {},
        [&](const at::Tensor& add_input, const at::Tensor& output_norm_input, int64_t bank_token_stride,
            double fused_output_eps, bool fuse_add, at::Tensor& output, at::Tensor& raw_prefix) {
            auto materialized = save_materialized ? at::empty_like(prefix) : output;
            EXEC_NPU_CMD(aclnnAttnResFwd, prefix, blocks, proj, norm,
                add_input, output_norm_input, eps, valid, bank_token_stride, write_idx,
                fused_output_eps, save_materialized, mix, fuse_add, optimize_prefill,
                output, raw_prefix, materialized);
            return std::tuple{output, raw_prefix, materialized};
        });
}

} // namespace vllm_ascend
