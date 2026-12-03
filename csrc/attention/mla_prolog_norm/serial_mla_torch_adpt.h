// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/extension.h>
#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {
using OptionalTensor = const c10::optional<at::Tensor>&;

// Both execution and Meta construct exactly the same public output shapes.
template<bool Meta>
std::tuple<at::Tensor, at::Tensor, at::Tensor> serial_mla_norm(
    const at::Tensor& down, const at::Tensor& gamma_q, const at::Tensor& gamma_kv,
    OptionalTensor sin, OptionalTensor cos, const at::Tensor& slots, OptionalTensor clip,
    at::Tensor kv_cache, at::Tensor kr_cache, int64_t weight_mode, int64_t kv_mode,
    double eps_q, double eps_kv)
{
    TORCH_CHECK(down.dim() == 2 && down.size(1) == 2112 && down.scalar_type() == at::kBFloat16,
                "expected a BF16 down projection with 2112 columns");
    const auto rows = down.size(0);
    TORCH_CHECK(rows > 0 && rows <= 65536 && slots.dim() == 1 && slots.numel() == rows &&
                slots.scalar_type() == at::kLong, "expected one int64 cache slot per token");
    TORCH_CHECK(gamma_q.numel() == 1536 && gamma_kv.numel() == 512 &&
                gamma_q.scalar_type() == at::kBFloat16 && gamma_kv.scalar_type() == at::kBFloat16,
                "expected BF16 query and KV norm weights of width 1536 and 512");
    TORCH_CHECK((weight_mode == 0 && kv_mode == 0) || (weight_mode == 2 && (kv_mode == 0 || kv_mode == 3)),
                "unsupported serial MLA quantization modes");
    TORCH_CHECK(kv_cache.is_contiguous() && kr_cache.is_contiguous() && kv_cache.dim() == 4 &&
                kv_cache.size(2) == 1, "expected dense PA_BSND cache storage");
    if (kv_mode == 3) {
        TORCH_CHECK(kv_cache.scalar_type() == at::kChar && kv_cache.size(3) == 656 && !kr_cache.numel(),
                    "expected a packed INT8 cache with 656 bytes per slot");
    } else {
        TORCH_CHECK(kv_cache.scalar_type() == at::kBFloat16 && kr_cache.scalar_type() == at::kBFloat16 &&
                    kr_cache.dim() == 4 && kv_cache.sizes().slice(0, 3) == kr_cache.sizes().slice(0, 3) &&
                    kv_cache.size(3) == 512 && kr_cache.size(3) == 64, "expected separate BF16 KV and KR caches");
    }
    const bool quant = weight_mode == 2;
    auto shape = std::vector<int64_t>{rows, 1536};
    auto empty = std::vector<int64_t>{0};
    auto norm = at::empty(quant ? empty : shape, down.options());
    auto q8 = at::empty(quant ? shape : empty, down.options().dtype(at::kChar));
    auto scale = at::empty({quant ? rows : 0}, down.options().dtype(at::kFloat));
    if constexpr (!Meta) {
        c10::optional<at::Tensor> smooth;
        const char* layout = "PA_BSND";
        EXEC_NPU_CMD(aclnnMlaPrologNorm, down, gamma_q, gamma_kv, sin, cos, slots, clip, smooth,
                     kv_cache, kr_cache, norm, q8, scale, weight_mode, kv_mode, int64_t{128},
                     eps_q, eps_kv, layout, 1.0, 1.0);
    }
    return {norm, q8, scale};
}

template<bool Meta>
std::tuple<at::Tensor, at::Tensor> serial_mla_split(
    const at::Tensor& up, OptionalTensor sin, OptionalTensor cos, int64_t heads, int64_t head_dim)
{
    constexpr int64_t rope_dim = 64;
    TORCH_CHECK(heads > 0 && heads <= 128 && head_dim > 0 && head_dim <= 256 && head_dim % 16 == 0 &&
                up.dim() == 2 && up.size(1) == heads * (head_dim + rope_dim) &&
                up.scalar_type() == at::kBFloat16, "invalid packed BF16 MLA query shape");
    auto qc = at::empty({heads, up.size(0), head_dim}, up.options());
    auto qr = at::empty({up.size(0), heads, rope_dim}, up.options());
    if constexpr (!Meta) {
        EXEC_NPU_CMD(aclnnMlaPrologQcQrSplit, up, sin, cos, qc, qr, heads, head_dim, rope_dim, int64_t{0});
    }
    return {qc, qr};
}
}  // namespace vllm_ascend
