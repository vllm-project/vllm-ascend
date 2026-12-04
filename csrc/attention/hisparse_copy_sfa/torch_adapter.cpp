// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include "fused_copy_sfa_c8.h"

namespace {
using at::Tensor;

void ubMissGatherC8(
    int64_t host_dev_ptr,
    Tensor& hot_kv,
    const Tensor& miss_host_rows,
    const Tensor& miss_hot_slots,
    const Tensor& miss_cnt,
    int64_t host_rows,
    int64_t hot_rows)
{
    TORCH_CHECK(host_dev_ptr != 0, "ub_miss_gather_c8: host_dev_ptr must be non-null mapped host address");
    TORCH_CHECK(hot_kv.is_contiguous(), "ub_miss_gather_c8: hot_kv must be contiguous");
    TORCH_CHECK(miss_host_rows.dim() == 2 && miss_hot_slots.dim() == 2 &&
                    miss_host_rows.sizes() == miss_hot_slots.sizes(),
                "ub_miss_gather_c8: miss tables must be matching 2D [B, U_miss_cap]");
    TORCH_CHECK(miss_cnt.dim() == 1 && miss_cnt.size(0) == miss_host_rows.size(0),
                "ub_miss_gather_c8: miss_cnt must be 1D [B]");
    TORCH_CHECK(miss_host_rows.scalar_type() == at::kInt &&
                    miss_hot_slots.scalar_type() == at::kInt &&
                    miss_cnt.scalar_type() == at::kInt,
                "ub_miss_gather_c8: miss index/count tensors must be int32");
    const int64_t b_dim = miss_host_rows.size(0);
    const int64_t u_miss_cap = miss_host_rows.size(1);
    TORCH_CHECK(b_dim > 0 && b_dim <= 128 && u_miss_cap > 0,
                "ub_miss_gather_c8: B must be in [1, 128] and U_miss_cap > 0");
    TORCH_CHECK(host_rows > 0 && hot_rows > 0,
                "ub_miss_gather_c8: host_rows and hot_rows must be positive");

    c10_npu::NPUGuard guard(hot_kv.device());
    auto npu_stream = c10_npu::getCurrentNPUStream();

    Tensor hot_c = hot_kv;
    Tensor mhr_c = miss_host_rows.contiguous();
    Tensor mhs_c = miss_hot_slots.contiguous();
    Tensor mcnt_c = miss_cnt.contiguous();

    const uint32_t B = static_cast<uint32_t>(b_dim);
    const uint32_t U_miss_cap = static_cast<uint32_t>(u_miss_cap);
    const uint32_t h_rows = static_cast<uint32_t>(host_rows);
    const uint32_t ht_rows = static_cast<uint32_t>(hot_rows);
    void* host_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(host_dev_ptr));

    at_npu::native::OpCommand::RunOpApiV2(
        "UbMissGatherC8",
        [npu_stream, host_ptr, hot_c, mhr_c, mhs_c, mcnt_c,
         B, U_miss_cap, h_rows, ht_rows]() -> int {
            launch_ub_miss_gather_c8(
                64u, npu_stream.stream(false),
                host_ptr,
                hot_c.data_ptr(),
                mhr_c.data_ptr(),
                mhs_c.data_ptr(),
                mcnt_c.data_ptr(),
                B, U_miss_cap, h_rows, ht_rows);
            return 0;
        });
}

void fusedCopySfaC8SharedKv(
    const Tensor& Q,
    int64_t host_dev_ptr,
    Tensor& hot_kv,
    const Tensor& hit_hot_slots,
    const Tensor& hit_tok_mask,
    const Tensor& hit_cnt,
    const Tensor& miss_host_rows,
    const Tensor& miss_hot_slots,
    const Tensor& miss_tok_mask,
    const Tensor& miss_cnt,
    Tensor& Out,
    Tensor& ws_k_hit,
    Tensor& ws_k_miss,
    Tensor& ws_p,
    int64_t B_in,
    int64_t T_in,
    int64_t host_rows,
    int64_t hot_rows,
    double scale_value)
{
    TORCH_CHECK(host_dev_ptr != 0, "fused_copy_sfa_c8_sharedkv: host_dev_ptr must be non-null");
    TORCH_CHECK(B_in > 0 && B_in <= 64, "fused_copy_sfa_c8_sharedkv: B must be in [1, 64]");
    TORCH_CHECK(T_in == 1 || T_in == 2 || T_in == 4 || T_in == 8,
                "fused_copy_sfa_c8_sharedkv: T must be 1, 2, 4, or 8");
    TORCH_CHECK(Q.dim() == 3 && Q.size(0) == B_in * T_in && Q.size(1) == 96 && Q.size(2) == 576 &&
                    Q.scalar_type() == at::kBFloat16,
                "fused_copy_sfa_c8_sharedkv: Q must be [B*T, 96, 576] bf16");
    TORCH_CHECK(Out.dim() == 3 && Out.size(0) == B_in * T_in && Out.size(1) == 96 && Out.size(2) == 512 &&
                    Out.scalar_type() == at::kBFloat16 && Out.is_contiguous(),
                "fused_copy_sfa_c8_sharedkv: Out must be contiguous [B*T, 96, 512] bf16");
    TORCH_CHECK(hot_kv.is_contiguous(), "fused_copy_sfa_c8_sharedkv: hot_kv must be contiguous");
    TORCH_CHECK(ws_k_hit.is_contiguous() && ws_k_miss.is_contiguous() && ws_p.is_contiguous() &&
                    ws_k_hit.scalar_type() == at::kBFloat16 &&
                    ws_k_miss.scalar_type() == at::kBFloat16 &&
                    ws_p.scalar_type() == at::kBFloat16,
                "fused_copy_sfa_c8_sharedkv: workspaces must be contiguous bf16");
    TORCH_CHECK(hit_hot_slots.dim() == 2 && hit_tok_mask.dim() == 2 &&
                    hit_hot_slots.size(0) == B_in && hit_tok_mask.sizes() == hit_hot_slots.sizes() &&
                    hit_cnt.dim() == 1 && hit_cnt.size(0) == B_in,
                "fused_copy_sfa_c8_sharedkv: hit metadata shape mismatch");
    TORCH_CHECK(miss_host_rows.dim() == 2 && miss_hot_slots.dim() == 2 && miss_tok_mask.dim() == 2 &&
                    miss_host_rows.size(0) == B_in &&
                    miss_hot_slots.sizes() == miss_host_rows.sizes() &&
                    miss_tok_mask.sizes() == miss_host_rows.sizes() &&
                    miss_cnt.dim() == 1 && miss_cnt.size(0) == B_in,
                "fused_copy_sfa_c8_sharedkv: miss metadata shape mismatch");
    TORCH_CHECK(hit_hot_slots.scalar_type() == at::kInt && hit_cnt.scalar_type() == at::kInt &&
                    miss_host_rows.scalar_type() == at::kInt && miss_hot_slots.scalar_type() == at::kInt &&
                    miss_cnt.scalar_type() == at::kInt &&
                    hit_tok_mask.scalar_type() == at::kByte && miss_tok_mask.scalar_type() == at::kByte,
                "fused_copy_sfa_c8_sharedkv: metadata dtype mismatch");
    TORCH_CHECK(host_rows > 0 && hot_rows > 0, "fused_copy_sfa_c8_sharedkv: host_rows/hot_rows must be positive");

    const uint32_t B = static_cast<uint32_t>(B_in);
    const uint32_t T = static_cast<uint32_t>(T_in);
    const uint32_t U_hit_cap = static_cast<uint32_t>(hit_hot_slots.size(1));
    const uint32_t U_miss_cap = static_cast<uint32_t>(miss_host_rows.size(1));
    const uint32_t h_rows = static_cast<uint32_t>(host_rows);
    const uint32_t ht_rows = static_cast<uint32_t>(hot_rows);
    const float scale_f = static_cast<float>(scale_value);
    void* host_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(host_dev_ptr));

    TORCH_CHECK(U_hit_cap > 0 && U_hit_cap <= 4096 && U_miss_cap > 0 && U_miss_cap <= 4096,
                "fused_copy_sfa_c8_sharedkv: U_hit_cap and U_miss_cap must be in [1, 4096]");
    const uint32_t reqs_per_wave = 32u / (T * 2u);
    TORCH_CHECK(static_cast<uint64_t>(ws_k_hit.numel()) >= static_cast<uint64_t>(2) * reqs_per_wave * U_hit_cap * 576,
                "fused_copy_sfa_c8_sharedkv: ws_k_hit too small");
    TORCH_CHECK(static_cast<uint64_t>(ws_k_miss.numel()) >= static_cast<uint64_t>(2) * reqs_per_wave * U_miss_cap * 576,
                "fused_copy_sfa_c8_sharedkv: ws_k_miss too small");
    TORCH_CHECK(static_cast<uint64_t>(ws_p.numel()) >= static_cast<uint64_t>(32) * 2 * 48 * 128,
                "fused_copy_sfa_c8_sharedkv: ws_p too small");

    c10_npu::NPUGuard guard(Q.device());
    auto npu_stream = c10_npu::getCurrentNPUStream();

    Tensor q_c = Q.contiguous();
    Tensor hot_c = hot_kv;
    Tensor hhs_c = hit_hot_slots.contiguous();
    Tensor htm_c = hit_tok_mask.contiguous();
    Tensor hcnt_c = hit_cnt.contiguous();
    Tensor mhr_c = miss_host_rows.contiguous();
    Tensor mhs_c = miss_hot_slots.contiguous();
    Tensor mtm_c = miss_tok_mask.contiguous();
    Tensor mcnt_c = miss_cnt.contiguous();
    Tensor out_c = Out;
    Tensor wkh_c = ws_k_hit;
    Tensor wkm_c = ws_k_miss;
    Tensor wsp_c = ws_p;

    at_npu::native::OpCommand::RunOpApiV2(
        "FusedCopySfaC8SharedKV",
        [npu_stream, q_c, host_ptr, hot_c,
         hhs_c, htm_c, hcnt_c,
         mhr_c, mhs_c, mtm_c, mcnt_c,
         out_c, wkh_c, wkm_c, wsp_c,
         B, T, U_hit_cap, U_miss_cap, h_rows, ht_rows, scale_f]() -> int {
            launch_fused_copy_sfa_c8_sharedkv(
                32u, npu_stream.stream(false),
                q_c.data_ptr(),
                host_ptr,
                hot_c.data_ptr(),
                hhs_c.data_ptr(),
                htm_c.data_ptr(),
                hcnt_c.data_ptr(),
                mhr_c.data_ptr(),
                mhs_c.data_ptr(),
                mtm_c.data_ptr(),
                mcnt_c.data_ptr(),
                out_c.data_ptr(),
                wkh_c.data_ptr(),
                wkm_c.data_ptr(),
                wsp_c.data_ptr(),
                B, T, U_hit_cap, U_miss_cap, h_rows, ht_rows, scale_f);
            return 0;
        });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "ub_miss_gather_c8("
        "int host_dev_ptr, Tensor(a!) hot_kv, Tensor miss_host_rows, Tensor miss_hot_slots, "
        "Tensor miss_cnt, int host_rows, int hot_rows) -> ()");
    m.def(
        "fused_copy_sfa_c8_sharedkv("
        "Tensor q, int host_dev_ptr, Tensor(a!) hot_kv, "
        "Tensor hit_hot_slots, Tensor hit_tok_mask, Tensor hit_cnt, "
        "Tensor miss_host_rows, Tensor miss_hot_slots, Tensor miss_tok_mask, Tensor miss_cnt, "
        "Tensor(b!) out, Tensor(c!) ws_k_hit, Tensor(d!) ws_k_miss, Tensor(e!) ws_p, "
        "int b_in, int t_in, int host_rows, int hot_rows, float scale_value) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("ub_miss_gather_c8", &ubMissGatherC8);
    m.impl("fused_copy_sfa_c8_sharedkv", &fusedCopySfaC8SharedKv);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("ub_miss_gather_c8",
           [](int64_t, Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t, int64_t) {});
    m.impl("fused_copy_sfa_c8_sharedkv",
           [](const Tensor&, int64_t, Tensor&, const Tensor&, const Tensor&, const Tensor&,
              const Tensor&, const Tensor&, const Tensor&, const Tensor&,
              Tensor&, Tensor&, Tensor&, Tensor&,
              int64_t, int64_t, int64_t, int64_t, double) {});
}
