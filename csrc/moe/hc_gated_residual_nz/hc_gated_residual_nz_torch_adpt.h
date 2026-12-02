// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <algorithm>
#include <tuple>

namespace vllm_ascend {

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_hc_gated_residual_nz(
    const at::Tensor& x,
    const at::Tensor& w_down_nz,
    const at::Tensor& w_up_nz,
    const at::Tensor& gamma,
    const c10::optional<at::Tensor>& prev_out,
    const c10::optional<at::Tensor>& prev_inject,
    double eps,
    int64_t channels,
    int64_t lowrank,
    bool use_combine)
{
    constexpr const char* op_name = "npu_hc_gated_residual_nz";
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                op_name, ": x must be contiguous 2D BF16 [M, D]");
    TORCH_CHECK(w_down_nz.scalar_type() == at::kBFloat16 && w_up_nz.scalar_type() == at::kBFloat16 &&
                w_down_nz.device() == x.device() && w_up_nz.device() == x.device(),
                op_name, ": w_down_nz and w_up_nz must be BF16 on the same device as x");
    TORCH_CHECK(gamma.dim() == 1 && gamma.scalar_type() == at::kFloat && gamma.is_contiguous() &&
                gamma.size(0) == x.size(1) && gamma.device() == x.device(),
                op_name, ": gamma must be contiguous 1D FP32 [D]");
    TORCH_CHECK(channels == 4 && lowrank == 320 && x.size(1) == 10240,
                op_name, ": specialized for Qwen4Exp D=10240, R=320, C=4");

    const int64_t m = x.size(0);
    const int64_t d = x.size(1);
    const int64_t h = d / channels;
    const bool fuse_combine = prev_out.has_value();
    const bool has_prev_inject = fuse_combine && prev_inject.has_value();

    if (fuse_combine) {
        TORCH_CHECK(prev_out->dim() == 2 && prev_out->size(0) == m && prev_out->size(1) == h &&
                    prev_out->scalar_type() == at::kBFloat16 && prev_out->device() == x.device() &&
                    prev_out->is_contiguous(),
                    op_name, ": prev_out must be contiguous BF16 [M, H]");
        if (has_prev_inject) {
            TORCH_CHECK(prev_inject->dim() == 2 && prev_inject->size(0) == m && prev_inject->size(1) == channels &&
                        prev_inject->scalar_type() == at::kBFloat16 && prev_inject->device() == x.device() &&
                        prev_inject->is_contiguous(),
                        op_name, ": prev_inject must be contiguous BF16 [M, C]");
        }
    }

    at::Tensor mixed = at::empty({m, h}, x.options());
    at::Tensor inject = use_combine ? at::empty({m, channels}, x.options()) : at::empty({0}, x.options());
    at::Tensor combined_out = fuse_combine ? at::empty({m, d}, x.options()) : x;

    if (m == 0) {
        return {combined_out, mixed, inject};
    }

    at::Tensor dummy_buf;
    if (!use_combine || !fuse_combine) {
        dummy_buf = at::empty({16}, x.options());
    }
    at::Tensor dummy_comb_buf;
    if (!fuse_combine) {
        dummy_comb_buf = at::empty({16}, x.options());
    }

    constexpr int64_t kMaxKernelRows = 512;
    for (int64_t start = 0; start < m; start += kMaxKernelRows) {
        const int64_t end = std::min<int64_t>(start + kMaxKernelRows, m);
        at::Tensor x_chunk = (start == 0 && end == m) ? x : x.slice(0, start, end);
        at::Tensor prev_out_chunk = fuse_combine
            ? ((start == 0 && end == m) ? *prev_out : prev_out->slice(0, start, end))
            : x_chunk;
        at::Tensor prev_inj_chunk = has_prev_inject
            ? ((start == 0 && end == m) ? *prev_inject : prev_inject->slice(0, start, end))
            : x_chunk;
        at::Tensor mixed_chunk = (start == 0 && end == m) ? mixed : mixed.slice(0, start, end);
        at::Tensor inj_chunk = use_combine
            ? ((start == 0 && end == m) ? inject : inject.slice(0, start, end))
            : dummy_buf;
        at::Tensor comb_chunk = fuse_combine
            ? ((start == 0 && end == m) ? combined_out : combined_out.slice(0, start, end))
            : dummy_comb_buf;

        EXEC_NPU_CMD(
            aclnnHcGatedResidualNz,
            x_chunk,
            w_down_nz,
            w_up_nz,
            gamma,
            prev_out_chunk,
            prev_inj_chunk,
            eps,
            channels,
            lowrank,
            use_combine,
            fuse_combine,
            has_prev_inject,
            mixed_chunk,
            inj_chunk,
            comb_chunk);
    }

    return {combined_out, mixed, inject};
}

} // namespace vllm_ascend
