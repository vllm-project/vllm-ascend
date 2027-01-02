// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cmath>

#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline void validate_fused_current_gated_delta_rule_replayssm_args(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    const at::Tensor& state_ref,
    const at::Tensor& d_window_ref,
    const at::Tensor& k_window_ref,
    const at::Tensor& decay_window_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& prev_accepted_tokens,
    const at::Tensor& prev_bank,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& gk,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel)
{
    TORCH_CHECK(std::isfinite(scale_value), "scale_value must be finite.");
    TORCH_CHECK(query.dim() == 3 && key.dim() == 3 && value.dim() == 3, "query/key/value must be 3D.");
    TORCH_CHECK(beta.dim() == 2, "beta must be 2D.");
    TORCH_CHECK(state_ref.dim() == 4, "state_ref must be 4D.");
    TORCH_CHECK(d_window_ref.dim() == 5 && k_window_ref.dim() == 5, "d_window_ref/k_window_ref must be 5D.");
    TORCH_CHECK(
        decay_window_ref.dim() == 4 || decay_window_ref.dim() == 5,
        "decay_window_ref must be 4D or 5D.");
    TORCH_CHECK(
        actual_seq_lengths.dim() == 1 && ssm_state_indices.dim() == 1 && buf_state_indices.dim() == 1 &&
            prev_accepted_tokens.dim() == 1 && prev_bank.dim() == 1,
        "index and control tensors must be 1D.");
    if (use_gate_in_kernel) {
        TORCH_CHECK(
            a.has_value() && A_log.has_value() && dt_bias.has_value(),
            "use_gate_in_kernel=True requires a, A_log, and dt_bias.");
        TORCH_CHECK(!g.has_value(), "g must be None when use_gate_in_kernel=True.");
    }
    (void)gk;
    (void)use_qk_l2norm_in_kernel;
    (void)use_beta_sigmoid_in_kernel;
}

inline at::Tensor npu_fused_current_gated_delta_rule_replayssm_out(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_window_ref,
    at::Tensor& k_window_ref,
    at::Tensor& decay_window_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& prev_accepted_tokens,
    const at::Tensor& prev_bank,
    at::Tensor& out,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& gk,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel)
{
    validate_fused_current_gated_delta_rule_replayssm_args(
        query,
        key,
        value,
        beta,
        state_ref,
        d_window_ref,
        k_window_ref,
        decay_window_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        prev_accepted_tokens,
        prev_bank,
        g,
        gk,
        a,
        A_log,
        dt_bias,
        scale_value,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel);
    TORCH_CHECK(
        out.sizes() == value.sizes() && out.scalar_type() == at::ScalarType::BFloat16,
        "npu_fused_current_gated_delta_rule_replayssm_out expects bfloat16 out matching value shape.");
    c10_npu::NPUGuard guard(query.device());
    const float scale_f = static_cast<float>(scale_value);
    EXEC_NPU_CMD(
        aclnnFusedCurrentGatedDeltaRuleReplayssm,
        query,
        key,
        value,
        beta,
        state_ref,
        d_window_ref,
        k_window_ref,
        decay_window_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        prev_accepted_tokens,
        prev_bank,
        g,
        gk,
        a,
        A_log,
        dt_bias,
        scale_f,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
        out);
    return out;
}

inline at::Tensor npu_fused_current_gated_delta_rule_replayssm(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_window_ref,
    at::Tensor& k_window_ref,
    at::Tensor& decay_window_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& prev_accepted_tokens,
    const at::Tensor& prev_bank,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& gk,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel)
{
    auto out = at::empty(value.sizes(), value.options().dtype(at::ScalarType::BFloat16));
    return npu_fused_current_gated_delta_rule_replayssm_out(
        query,
        key,
        value,
        beta,
        state_ref,
        d_window_ref,
        k_window_ref,
        decay_window_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        prev_accepted_tokens,
        prev_bank,
        out,
        g,
        gk,
        a,
        A_log,
        dt_bias,
        scale_value,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel);
}

inline at::Tensor npu_fused_current_gated_delta_rule_replayssm_meta(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_window_ref,
    at::Tensor& k_window_ref,
    at::Tensor& decay_window_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& prev_accepted_tokens,
    const at::Tensor& prev_bank,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& gk,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel)
{
    validate_fused_current_gated_delta_rule_replayssm_args(
        query,
        key,
        value,
        beta,
        state_ref,
        d_window_ref,
        k_window_ref,
        decay_window_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        prev_accepted_tokens,
        prev_bank,
        g,
        gk,
        a,
        A_log,
        dt_bias,
        scale_value,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel);
    return at::empty_symint(value.sym_sizes(), value.options().dtype(at::ScalarType::BFloat16));
}

inline at::Tensor npu_fused_current_gated_delta_rule_replayssm_out_meta(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_window_ref,
    at::Tensor& k_window_ref,
    at::Tensor& decay_window_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& prev_accepted_tokens,
    const at::Tensor& prev_bank,
    at::Tensor& out,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& gk,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_gate_in_kernel,
    bool use_beta_sigmoid_in_kernel)
{
    validate_fused_current_gated_delta_rule_replayssm_args(
        query,
        key,
        value,
        beta,
        state_ref,
        d_window_ref,
        k_window_ref,
        decay_window_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        prev_accepted_tokens,
        prev_bank,
        g,
        gk,
        a,
        A_log,
        dt_bias,
        scale_value,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel);
    TORCH_CHECK(
        out.sizes() == value.sizes() && out.scalar_type() == at::ScalarType::BFloat16,
        "out must have the same shape as value and dtype bfloat16");
    return out;
}

}  // namespace vllm_ascend
