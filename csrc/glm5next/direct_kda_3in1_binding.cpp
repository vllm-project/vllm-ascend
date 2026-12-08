// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for Pure-AIV 3-in-1 KDA Super-Kernel.
// Registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"

#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

extern "C" uint32_t aclrtlaunch_glm5next_direct_kda_3in1_kernel(
    uint32_t numBlocks, void* stream,
    void* qkvRaw, void* convWeight, void* convState,
    void* rawGate1, void* rawBeta, void* gate2,
    void* ssmState, void* cuSeqlens, void* convIndices, void* ssmIndices,
    void* numAccepted, void* aLog, void* dtBias, void* oNormW, void* out,
    int64_t H, int64_t B, int64_t T, int64_t outTokens,
    int64_t convStateCap, int64_t convStateLen, int64_t convStateSlotStride,
    int64_t ssmStateCap, int64_t convIdxStride0, int64_t convIdxSpan,
    int64_t ssmIdxStride, int64_t ssmIdxCount,
    int64_t qkvRowStride, int64_t g1TokStride, int64_t betaTokStride, int64_t g2TokStride,
    int64_t ssmStride0, int64_t ssmStride1,
    float scale, float lowerBound, float normEps,
    int64_t nullConvSlotId,
    int32_t hasAccepted, int32_t cuIsI64, int32_t convIdxIsI64,
    int32_t ssmIdxIsI64, int32_t accIsI64, int32_t oNormWIsBf16);

namespace vllm_ascend::glm5next {

namespace {

struct DirectKda3in1LaunchArgs {
    uint32_t nblk;
    aclrtStream stream;
    void* p_qkv;
    void* p_cw;
    void* p_cs;
    void* p_g1;
    void* p_b;
    void* p_g2;
    void* p_ss;
    void* p_cu;
    void* p_cidx;
    void* p_sidx;
    void* p_acc;
    void* p_al;
    void* p_dt;
    void* p_onw;
    void* p_out;
    int64_t H;
    int64_t B;
    int64_t T;
    int64_t out_tokens;
    int64_t conv_state_cap;
    int64_t conv_state_len;
    int64_t conv_state_slot_stride;
    int64_t ssm_state_cap;
    int64_t conv_idx_stride0;
    int64_t conv_idx_span;
    int64_t ssm_idx_stride;
    int64_t ssm_idx_count;
    int64_t qkv_rs;
    int64_t g1_ts;
    int64_t b_ts;
    int64_t g2_ts;
    int64_t s0;
    int64_t s1;
    float scale;
    float lower_bound;
    float norm_eps;
    int64_t null_conv_slot_id;
    int32_t has_acc;
    int32_t cu_i64;
    int32_t conv_idx_i64;
    int32_t ssm_idx_i64;
    int32_t acc_i64;
    int32_t onorm_w_bf16;
};

// Physical/algorithmic bounds matching csrc/glm5next/direct_kda_3in1_a3.cpp UB layout.
constexpr int64_t k3in1MaxH = 64;
constexpr int64_t k3in1K = 128;
constexpr int64_t k3in1V = 128;
constexpr int64_t k3in1Width = 4;
constexpr int64_t k3in1HistLen = 3;
constexpr int64_t k3in1MaxB = 32;
constexpr int64_t k3in1MaxMetaIdx = 256;

inline int32_t get_3in1_index_dtype(const at::Tensor& t)
{
    if (t.scalar_type() == at::kInt) {
        return 0;
    }
    if (t.scalar_type() == at::kLong) {
        return 1;
    }
    return -1;
}

c10::optional<at::Tensor> direct_kda_3in1(
    const at::Tensor& qkv_raw,
    const at::Tensor& conv_weight,
    at::Tensor& conv_state,
    const at::Tensor& raw_gate1,
    const at::Tensor& raw_beta,
    const at::Tensor& gate2,
    at::Tensor& ssm_state,
    const at::Tensor& cu_seqlens,
    const at::Tensor& conv_indices,
    const at::Tensor& ssm_indices,
    const c10::optional<at::Tensor>& num_accepted,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& o_norm_weight,
    const c10::optional<at::Tensor>& output_buffer,
    double scale_d,
    double lower_bound_d,
    double norm_eps_d,
    int64_t aiv_cores,
    bool fallback_on_non_nd,
    bool all_rows_active_single_token,
    int64_t null_conv_slot_id)
{
    if (!qkv_raw.is_privateuseone()) {
        return c10::nullopt;
    }
    const auto dev = qkv_raw.device();
    const c10_npu::NPUGuard device_guard(dev);

    if (conv_weight.device() != dev || conv_state.device() != dev ||
        raw_gate1.device() != dev || raw_beta.device() != dev || gate2.device() != dev ||
        ssm_state.device() != dev || cu_seqlens.device() != dev ||
        conv_indices.device() != dev || ssm_indices.device() != dev ||
        a_log.device() != dev || dt_bias.device() != dev || o_norm_weight.device() != dev ||
        (num_accepted.has_value() && num_accepted->device() != dev) ||
        (output_buffer.has_value() && output_buffer->device() != dev)) {
        return c10::nullopt;
    }

    if (!is_native_npu_storage(qkv_raw) || !is_native_npu_storage(conv_weight) || !is_native_npu_storage(conv_state) ||
        !is_native_npu_storage(raw_gate1) || !is_native_npu_storage(raw_beta) || !is_native_npu_storage(gate2) ||
        !is_native_npu_storage(ssm_state) || !is_native_npu_storage(cu_seqlens) ||
        !is_native_npu_storage(conv_indices) || !is_native_npu_storage(ssm_indices) ||
        !is_native_npu_storage(a_log) || !is_native_npu_storage(dt_bias) || !is_native_npu_storage(o_norm_weight) ||
        (num_accepted.has_value() && !is_native_npu_storage(*num_accepted)) ||
        (output_buffer.has_value() && !is_native_npu_storage(*output_buffer))) {
        return c10::nullopt;
    }

    auto check_fmt = [&](const at::Tensor& t, const char* name) -> bool {
        if (is_nd_or_nchw_format(t)) {
            return true;
        }
        if (fallback_on_non_nd) {
            return false;
        }
        TORCH_CHECK(false, name, " must have contiguous base format ACL_FORMAT_ND or ACL_FORMAT_NCHW");
        return false;
    };
    if (!check_fmt(qkv_raw, "qkv_raw") || !check_fmt(conv_weight, "conv_weight") ||
        !check_fmt(conv_state, "conv_state") || !check_fmt(raw_gate1, "raw_gate1") ||
        !check_fmt(raw_beta, "raw_beta") || !check_fmt(gate2, "gate2") ||
        !check_fmt(ssm_state, "ssm_state") || !check_fmt(cu_seqlens, "cu_seqlens") ||
        !check_fmt(conv_indices, "conv_indices") || !check_fmt(ssm_indices, "ssm_indices") ||
        !check_fmt(a_log, "a_log") || !check_fmt(dt_bias, "dt_bias") ||
        !check_fmt(o_norm_weight, "o_norm_weight") ||
        (num_accepted.has_value() && !check_fmt(*num_accepted, "num_accepted")) ||
        (output_buffer.has_value() && !check_fmt(*output_buffer, "output_buffer"))) {
        return c10::nullopt;
    }

    const float scale = static_cast<float>(scale_d);
    const float lower_bound = static_cast<float>(lower_bound_d);
    if (!is_valid_fp32_pos(norm_eps_d)) {
        return c10::nullopt;
    }
    const float norm_eps = static_cast<float>(norm_eps_d);
    if (!std::isfinite(scale) || !std::isfinite(lower_bound) ||
        lower_bound < -5.0f || lower_bound >= 0.0f ||
        aiv_cores < 1 || aiv_cores > static_cast<int64_t>(UINT32_MAX) ||
        conv_state.requires_grad() || ssm_state.requires_grad() ||
        (output_buffer.has_value() && output_buffer->requires_grad())) {
        return c10::nullopt;
    }

    constexpr int64_t kMaxDmaGapBytes = static_cast<int64_t>(UINT32_MAX);

    if (qkv_raw.dim() != 2 || qkv_raw.scalar_type() != at::kBFloat16) {
        return c10::nullopt;
    }
    const int64_t T = qkv_raw.size(0);
    const int64_t dim = qkv_raw.size(1);
    if (T < 1 || dim <= 0 || (dim % (3 * k3in1K)) != 0) {
        return c10::nullopt;
    }
    const int64_t H = dim / (3 * k3in1K);
    if (H < 1 || H > k3in1MaxH) {
        return c10::nullopt;
    }
    const int64_t proj = H * k3in1K;
    if (qkv_raw.stride(1) != 1 || qkv_raw.stride(0) < dim ||
        (qkv_raw.stride(0) - k3in1K) > (kMaxDmaGapBytes / 2)) {
        return c10::nullopt;
    }

    if (conv_weight.dim() != 2 || conv_weight.size(0) != k3in1Width || conv_weight.size(1) != dim ||
        conv_weight.scalar_type() != at::kBFloat16 || !conv_weight.is_contiguous() ||
        (conv_weight.storage_offset() % 16 != 0) ||
        ((reinterpret_cast<std::uintptr_t>(conv_weight.data_ptr()) & 31u) != 0)) {
        return c10::nullopt;
    }

    if (conv_state.dim() != 3 || conv_state.size(0) < 1 ||
        conv_state.size(1) < k3in1HistLen || conv_state.size(2) != dim ||
        conv_state.scalar_type() != at::kBFloat16) {
        return c10::nullopt;
    }
    // Contiguous conv_state uses null_block_id=0 in stock causal_conv1d.py; require non-contiguous
    // paged Mamba conv_state so slot 0 semantics never diverge.
    if (conv_state.is_contiguous()) {
        return c10::nullopt;
    }
    const int64_t conv_state_len = conv_state.size(1);
    if (conv_state.stride(2) != 1 || conv_state.stride(1) != dim ||
        conv_state.stride(0) < conv_state_len * dim ||
        (conv_state.stride(0) % 16 != 0) ||
        (conv_state.storage_offset() % 16 != 0) ||
        ((reinterpret_cast<std::uintptr_t>(conv_state.data_ptr()) & 31u) != 0)) {
        return c10::nullopt;
    }

    if (cu_seqlens.dim() != 1 || !cu_seqlens.is_contiguous() || cu_seqlens.size(0) < 2) {
        return c10::nullopt;
    }
    const int64_t B = cu_seqlens.size(0) - 1;
    if (B < 1 || B > k3in1MaxB || T > B * 4) {
        return c10::nullopt;
    }
    // Speculative varlen causal_conv1d_update switches to 2D single-token mode at T == B;
    // fall back cleanly unless T > B so speculative T == B matches stock semantics.
    if (num_accepted.has_value() && T <= B) {
        return c10::nullopt;
    }
    // Plain decode at T == B also triggers stock 2D Conv1d (row r -> req r), which diverges
    // from cu_seqlens addressing if an interior row is inactive (e.g. cu=[0,1,1,2]); require
    // host proof that every row has one live token AND refuse during ACLGraph capture so a
    // replay with mutated cu_seqlens can never bypass host guards.
    if (!num_accepted.has_value() && T == B) {
        if (!all_rows_active_single_token || is_stream_capturing_or_unknown(dev.index())) {
            return c10::nullopt;
        }
    }

    if (raw_gate1.dim() != 4 || raw_gate1.size(0) != 1 || raw_gate1.size(1) != T ||
        raw_gate1.size(2) != H || raw_gate1.size(3) != k3in1K ||
        raw_gate1.scalar_type() != at::kBFloat16 ||
        raw_gate1.stride(3) != 1 || raw_gate1.stride(2) != k3in1K ||
        raw_gate1.stride(1) < proj ||
        (raw_gate1.stride(1) - k3in1K) > (kMaxDmaGapBytes / 2)) {
        return c10::nullopt;
    }

    if (raw_beta.dim() != 3 || raw_beta.size(0) != 1 || raw_beta.size(1) != T ||
        raw_beta.size(2) != H || raw_beta.scalar_type() != at::kBFloat16 ||
        raw_beta.stride(2) != 1 || raw_beta.stride(1) < H ||
        (raw_beta.stride(1) - H) > (kMaxDmaGapBytes / 2)) {
        return c10::nullopt;
    }

    if (gate2.dim() != 3 || gate2.size(0) != T || gate2.size(1) != H || gate2.size(2) != k3in1V ||
        gate2.scalar_type() != at::kBFloat16 ||
        gate2.stride(2) != 1 || gate2.stride(1) != k3in1V ||
        gate2.stride(0) < proj ||
        (gate2.stride(0) - k3in1V) > (kMaxDmaGapBytes / 2)) {
        return c10::nullopt;
    }

    if (ssm_state.dim() != 4 || ssm_state.size(0) < 1 || ssm_state.size(1) != H ||
        ssm_state.size(2) != k3in1V || ssm_state.size(3) != k3in1K || ssm_state.scalar_type() != at::kFloat) {
        return c10::nullopt;
    }
    const __int128 min_ssm_slot_stride =
        static_cast<__int128>(H - 1) * static_cast<__int128>(ssm_state.stride(1)) +
        static_cast<__int128>(k3in1V * k3in1K);
    if (ssm_state.stride(3) != 1 || ssm_state.stride(2) != k3in1K ||
        ssm_state.stride(1) < k3in1V * k3in1K || (ssm_state.stride(1) % 8 != 0) ||
        static_cast<__int128>(ssm_state.stride(0)) < min_ssm_slot_stride ||
        (ssm_state.stride(0) % 8 != 0) || (ssm_state.storage_offset() % 8 != 0) ||
        ((reinterpret_cast<std::uintptr_t>(ssm_state.data_ptr()) & 31u) != 0)) {
        return c10::nullopt;
    }

    if ((conv_indices.dim() != 1 && conv_indices.dim() != 2) || conv_indices.size(0) < B ||
        (conv_indices.dim() == 2 && conv_indices.size(1) < 1) || conv_indices.stride(0) < 1) {
        return c10::nullopt;
    }
    const int64_t conv_idx_stride0 = conv_indices.stride(0);
    if (B > 1 && conv_idx_stride0 > (k3in1MaxMetaIdx - 1) / (B - 1)) {
        return c10::nullopt;
    }
    const int64_t conv_idx_span = (B - 1) * conv_idx_stride0 + 1;

    if ((ssm_indices.dim() != 1 && ssm_indices.dim() != 2) || !ssm_indices.is_contiguous()) {
        return c10::nullopt;
    }
    if (ssm_indices.dim() == 1) {
        if (ssm_indices.size(0) < T) {
            return c10::nullopt;
        }
    } else {
        if (ssm_indices.size(0) != B || ssm_indices.size(1) < 1) {
            return c10::nullopt;
        }
    }
    const int64_t ssm_idx_count = ssm_indices.numel();
    if (ssm_idx_count < 1 || ssm_idx_count > k3in1MaxMetaIdx) {
        return c10::nullopt;
    }

    if (num_accepted.has_value() &&
        (num_accepted->dim() != 1 || !num_accepted->is_contiguous() || num_accepted->size(0) != B)) {
        return c10::nullopt;
    }

    if (a_log.scalar_type() != at::kFloat || !a_log.is_contiguous() || a_log.numel() != H) {
        return c10::nullopt;
    }
    const bool valid_dt_shape =
        (dt_bias.dim() == 1 && dt_bias.size(0) == proj) ||
        (dt_bias.dim() == 2 && dt_bias.size(0) == H && dt_bias.size(1) == k3in1K);
    if (dt_bias.scalar_type() != at::kFloat || !dt_bias.is_contiguous() || !valid_dt_shape) {
        return c10::nullopt;
    }

    if (o_norm_weight.dim() != 1 || o_norm_weight.size(0) != k3in1V || !o_norm_weight.is_contiguous() ||
        (o_norm_weight.scalar_type() != at::kFloat && o_norm_weight.scalar_type() != at::kBFloat16)) {
        return c10::nullopt;
    }
    const int32_t onorm_w_bf16 = (o_norm_weight.scalar_type() == at::kBFloat16) ? 1 : 0;

    const int32_t cu_i64 = get_3in1_index_dtype(cu_seqlens);
    const int32_t conv_idx_i64 = get_3in1_index_dtype(conv_indices);
    const int32_t ssm_idx_i64 = get_3in1_index_dtype(ssm_indices);
    const int32_t has_acc = num_accepted.has_value() ? 1 : 0;
    const int32_t acc_i64 = has_acc ? get_3in1_index_dtype(*num_accepted) : 0;
    if (cu_i64 < 0 || conv_idx_i64 < 0 || ssm_idx_i64 < 0 || acc_i64 < 0) {
        return c10::nullopt;
    }

    auto aliases_any_read_input = [&](const at::Tensor& dst) -> bool {
        return tensors_overlap_bytes(dst, qkv_raw) ||
               tensors_overlap_bytes(dst, conv_weight) ||
               tensors_overlap_bytes(dst, raw_gate1) ||
               tensors_overlap_bytes(dst, raw_beta) ||
               tensors_overlap_bytes(dst, gate2) ||
               tensors_overlap_bytes(dst, cu_seqlens) ||
               tensors_overlap_bytes(dst, conv_indices) ||
               tensors_overlap_bytes(dst, ssm_indices) ||
               tensors_overlap_bytes(dst, a_log) ||
               tensors_overlap_bytes(dst, dt_bias) ||
               tensors_overlap_bytes(dst, o_norm_weight) ||
               (has_acc && tensors_overlap_bytes(dst, *num_accepted));
    };

    auto conv_ssm_disjoint = [&]() -> bool {
        if (!tensors_overlap_bytes(conv_state, ssm_state)) {
            return true;
        }
        const auto p_conv = reinterpret_cast<uintptr_t>(conv_state.data_ptr());
        const auto p_ssm = reinterpret_cast<uintptr_t>(ssm_state.data_ptr());
        const size_t conv_slot_bytes = static_cast<size_t>(conv_state_len) * static_cast<size_t>(dim) * 2U;
        const size_t ssm_slot_bytes =
            (static_cast<size_t>(H - 1) * static_cast<size_t>(ssm_state.stride(1)) +
             static_cast<size_t>(k3in1V * k3in1K)) * 4U;
        const size_t conv_stride_bytes = static_cast<size_t>(conv_state.stride(0)) * 2U;
        const size_t ssm_stride_bytes = static_cast<size_t>(ssm_state.stride(0)) * 4U;
        if (conv_stride_bytes == ssm_stride_bytes && conv_state.size(0) == ssm_state.size(0)) {
            const size_t page_bytes = conv_stride_bytes;
            if (p_conv < p_ssm) {
                const size_t delta = p_ssm - p_conv;
                if (delta >= conv_slot_bytes && delta <= page_bytes && (page_bytes - delta) >= ssm_slot_bytes) {
                    return true;
                }
            } else if (p_ssm < p_conv) {
                const size_t delta = p_conv - p_ssm;
                if (delta >= ssm_slot_bytes && delta <= page_bytes && (page_bytes - delta) >= conv_slot_bytes) {
                    return true;
                }
            }
        }
        return false;
    };

    if (aliases_any_read_input(conv_state) || aliases_any_read_input(ssm_state) || !conv_ssm_disjoint()) {
        return c10::nullopt;
    }

    at::Tensor out;
    if (output_buffer.has_value()) {
        out = *output_buffer;
        if (out.dim() != 4 || out.size(0) != 1 || out.size(1) < T ||
            out.size(2) != H || out.size(3) != k3in1V ||
            out.scalar_type() != at::kBFloat16 || !out.is_contiguous() ||
            (out.storage_offset() % 16 != 0) ||
            ((reinterpret_cast<std::uintptr_t>(out.data_ptr()) & 31u) != 0) ||
            tensors_overlap_bytes(out, conv_state) || tensors_overlap_bytes(out, ssm_state) ||
            aliases_any_read_input(out)) {
            return c10::nullopt;
        }
    } else {
        out = at::empty({1, T, H, k3in1V}, qkv_raw.options());
        if (!is_native_npu_storage(out) || !is_nd_or_nchw_format(out) ||
            (out.storage_offset() % 16 != 0) ||
            ((reinterpret_cast<std::uintptr_t>(out.data_ptr()) & 31u) != 0)) {
            return c10::nullopt;
        }
    }

    const int64_t out_tokens = out.size(1);
    const int64_t conv_state_cap = conv_state.size(0);
    const int64_t conv_state_slot_stride = conv_state.stride(0);
    const int64_t ssm_state_cap = ssm_state.size(0);
    const int64_t ssm_idx_stride = (ssm_indices.dim() == 2) ? ssm_indices.size(1) : 0;
    const int64_t qkv_rs = qkv_raw.stride(0);
    const int64_t g1_ts = raw_gate1.stride(1);
    const int64_t b_ts = raw_beta.stride(1);
    const int64_t g2_ts = gate2.stride(0);
    const int64_t s0 = ssm_state.stride(0);
    const int64_t s1 = ssm_state.stride(1);

    const int64_t total_work = std::max<int64_t>(B * H, out_tokens);
    const uint32_t nblk = static_cast<uint32_t>(std::min<int64_t>(aiv_cores, std::max<int64_t>(1, total_work)));

    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);
    record_native_stream(qkv_raw, npu_stream);
    record_native_stream(conv_weight, npu_stream);
    record_native_stream(conv_state, npu_stream);
    record_native_stream(raw_gate1, npu_stream);
    record_native_stream(raw_beta, npu_stream);
    record_native_stream(gate2, npu_stream);
    record_native_stream(ssm_state, npu_stream);
    record_native_stream(cu_seqlens, npu_stream);
    record_native_stream(conv_indices, npu_stream);
    record_native_stream(ssm_indices, npu_stream);
    record_native_stream(a_log, npu_stream);
    record_native_stream(dt_bias, npu_stream);
    record_native_stream(o_norm_weight, npu_stream);
    record_native_stream(out, npu_stream);
    if (has_acc) {
        record_native_stream(*num_accepted, npu_stream);
    }

    const DirectKda3in1LaunchArgs launch_args{
        nblk, stream,
        qkv_raw.data_ptr(), conv_weight.data_ptr(), conv_state.data_ptr(),
        raw_gate1.data_ptr(), raw_beta.data_ptr(), gate2.data_ptr(), ssm_state.data_ptr(),
        cu_seqlens.data_ptr(), conv_indices.data_ptr(), ssm_indices.data_ptr(),
        has_acc ? num_accepted->data_ptr() : nullptr,
        a_log.data_ptr(), dt_bias.data_ptr(), o_norm_weight.data_ptr(), out.data_ptr(),
        H, B, T, out_tokens, conv_state_cap, conv_state_len, conv_state_slot_stride,
        ssm_state_cap, conv_idx_stride0, conv_idx_span,
        ssm_idx_stride, ssm_idx_count,
        qkv_rs, g1_ts, b_ts, g2_ts, s0, s1,
        scale, lower_bound, norm_eps, null_conv_slot_id,
        has_acc, cu_i64, conv_idx_i64, ssm_idx_i64, acc_i64, onorm_w_bf16,
    };
    at_npu::native::PROC_FUNC cmd_fn = [launch_args]() -> int {
        const uint32_t ret = aclrtlaunch_glm5next_direct_kda_3in1_kernel(
            launch_args.nblk, launch_args.stream,
            launch_args.p_qkv, launch_args.p_cw, launch_args.p_cs, launch_args.p_g1,
            launch_args.p_b, launch_args.p_g2, launch_args.p_ss,
            launch_args.p_cu, launch_args.p_cidx, launch_args.p_sidx, launch_args.p_acc,
            launch_args.p_al, launch_args.p_dt, launch_args.p_onw, launch_args.p_out,
            launch_args.H, launch_args.B, launch_args.T, launch_args.out_tokens,
            launch_args.conv_state_cap, launch_args.conv_state_len, launch_args.conv_state_slot_stride,
            launch_args.ssm_state_cap, launch_args.conv_idx_stride0, launch_args.conv_idx_span,
            launch_args.ssm_idx_stride, launch_args.ssm_idx_count,
            launch_args.qkv_rs, launch_args.g1_ts, launch_args.b_ts, launch_args.g2_ts,
            launch_args.s0, launch_args.s1,
            launch_args.scale, launch_args.lower_bound, launch_args.norm_eps,
            launch_args.null_conv_slot_id,
            launch_args.has_acc, launch_args.cu_i64, launch_args.conv_idx_i64,
            launch_args.ssm_idx_i64, launch_args.acc_i64, launch_args.onorm_w_bf16);
        if (ret != 0) {
            TORCH_CHECK(false,
                        "glm5next_direct_kda_3in1: aclrtlaunch_glm5next_direct_kda_3in1_kernel failed, ret=", ret);
            return static_cast<int>(ret);
        }
        return 0;
    };
    static const std::string kOpName("kda3in1");
    at_npu::native::OpCommand::RunOpApiV2(kOpName, cmd_fn, false);

    bump_version_if_needed(conv_state);
    bump_version_if_needed(ssm_state);
    if (output_buffer.has_value()) {
        bump_version_if_needed(out);
    }

    return out;
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "glm5next_direct_kda_3in1("
        "Tensor qkv_raw, Tensor conv_weight, Tensor(a!) conv_state, "
        "Tensor raw_gate1, Tensor raw_beta, Tensor gate2, Tensor(b!) ssm_state, "
        "Tensor cu_seqlens, Tensor conv_indices, Tensor ssm_indices, "
        "Tensor? num_accepted, Tensor a_log, Tensor dt_bias, Tensor o_norm_weight, "
        "Tensor(c!)? output_buffer, float scale, float lower_bound, float norm_eps, "
        "int aiv_cores, bool fallback_on_non_nd=False, "
        "bool all_rows_active_single_token=False, "
        "int null_conv_slot_id=-1) -> Tensor(c!)?");
    ops.impl("glm5next_direct_kda_3in1", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_kda_3in1);
}
