// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <tuple>

#include "../attn_res_fwd/attn_res_fwd_validation.h"
#include "attn_res_fwd_with_expert_add_check.h"

namespace vllm_ascend {
std::tuple<at::Tensor, at::Tensor> attn_res_fwd_with_expert_add(
    const at::Tensor& prefix, const at::Tensor& shared, const at::Tensor& routed,
    at::Tensor blocks, const at::Tensor& proj, const at::Tensor& norm,
    double eps, int64_t valid, const c10::optional<at::Tensor>& output_norm,
    double output_eps, int64_t write_idx, bool optimize_prefill)
{
    constexpr const char* op_name = "attn_res_fwd_with_expert_add";
    TORCH_CHECK(AttnResFwd::IsValidNormEpsilon(eps),
                op_name, ": norm_eps must be finite and positive in float32");
    TORCH_CHECK(prefix.dim() == 2 && blocks.dim() == 3 &&
                blocks.size(0) == prefix.size(0) && blocks.size(2) == prefix.size(1),
                op_name, ": invalid prefix/bank shape");
    TORCH_CHECK(proj.dim() == 2 && proj.size(0) == 1 && proj.size(1) == prefix.size(1) &&
                norm.dim() == 1 && norm.size(0) == prefix.size(1), op_name, ": invalid weights");
    // Validate extents before any signed capacity * H arithmetic, including
    // zero-token views whose dimensions can exceed the backing allocation.
    TORCH_CHECK(AttnResFwd::IsValidBankExtent(prefix.size(0), blocks.size(1), prefix.size(1),
                                            valid, blocks.stride(0), write_idx),
                op_name, ": invalid bank extent/write slot");
    const at::Tensor* inputs[] = {&prefix, &blocks, &proj, &norm};
    for (const at::Tensor* tensor : inputs) {
        TORCH_CHECK(tensor->scalar_type() == at::kBFloat16 && tensor->device() == prefix.device(),
                    op_name, ": inputs must be BF16 on the same device");
        TORCH_CHECK(write_idx < 0 || tensor == &blocks || !blocks.is_alias_of(*tensor),
                    op_name, ": writable bank must not alias read-only inputs");
    }
    TORCH_CHECK(prefix.is_contiguous() && proj.is_contiguous() && norm.is_contiguous() &&
                blocks.stride(2) == 1 && blocks.stride(1) == prefix.size(1),
                op_name, ": prefix/weights/individual bank rows must be contiguous");
    detail::check_attn_res_expert_addend(prefix, shared);
    detail::check_attn_res_expert_addend(prefix, routed);
    TORCH_CHECK(write_idx < 0 || !blocks.is_alias_of(shared),
                op_name, ": writable bank must not alias shared output");
    TORCH_CHECK(write_idx < 0 || !blocks.is_alias_of(routed),
                op_name, ": writable bank must not alias routed output");
    if (output_norm.has_value()) {
        TORCH_CHECK(output_norm->sizes() == norm.sizes() && output_norm->dtype() == prefix.dtype() &&
                    output_norm->device() == prefix.device() && output_norm->is_contiguous() &&
                    AttnResFwd::IsValidNormEpsilon(output_eps),
                    op_name, ": invalid output norm");
        TORCH_CHECK(write_idx < 0 || !blocks.is_alias_of(*output_norm),
                    op_name, ": writable bank must not alias read-only inputs");
    }
    auto output = at::empty_like(prefix);
    auto raw_prefix = at::empty_like(prefix);
    const auto output_norm_input = output_norm.value_or(norm);
    const auto bank_token_stride = blocks.stride(0);
    const double fused_output_eps = output_norm.has_value() ? output_eps : 0.0;
    EXEC_NPU_CMD(aclnnAttnResFwdWithExpertAdd, prefix, blocks, proj, norm,
        shared, output_norm_input, routed, eps, valid, bank_token_stride, write_idx,
        fused_output_eps, optimize_prefill, output, raw_prefix);
    return {output, raw_prefix};
}

} // namespace vllm_ascend
