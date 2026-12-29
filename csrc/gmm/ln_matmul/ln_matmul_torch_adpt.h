// SPDX-License-Identifier: Apache-2.0
/*
 * ln_matmul_torch_adpt.h — torch-side host for the fused
 * LayerNorm + MatMul aclnn custom op (Ascend 910_93, 混合核 1:2).
 *
 *   torch.ops._C_ascend.ln_matmul(x, weight, bias?, gamma, beta, transpose_weight) -> y
 *     x      : (..., K)   bf16/fp16 ND
 *     weight : (K, N) 或 transpose_weight 时 (N, K)
 *     bias   : (N)        fp32, 可选(内核固定按 fp32 在 cube 内累加)
 *     gamma  : (K), beta : (K)
 *     y      : (..., N)   与 x 同 rank/同 dtype
 *
 *   y = LayerNorm(x; gamma, beta) @ weight(+bias)
 *
 * kernel 侧 LN 归约要求 K 为 64 的倍数且 >= 128。
 */

#include <ATen/ATen.h>
#include <c10/util/optional.h>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace ascend_kernel {

inline at::Tensor ln_matmul(const at::Tensor& x, const at::Tensor& weight,
                            c10::optional<at::Tensor> bias, const at::Tensor& gamma, const at::Tensor& beta,
                            bool transpose_weight)
{
    TORCH_CHECK(x.is_privateuseone(), "ln_matmul: x must be a NPU device tensor");
    TORCH_CHECK(weight.is_privateuseone(), "ln_matmul: weight must be a NPU device tensor");
    TORCH_CHECK(gamma.is_privateuseone() && beta.is_privateuseone(), "ln_matmul: gamma/beta must be NPU tensors");
    TORCH_CHECK(x.dim() >= 2, "ln_matmul: x must be at least 2-D (..., K)");
    TORCH_CHECK(weight.dim() == 2, "ln_matmul: weight must be 2-D");

    const auto dtype = x.scalar_type();
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf, "ln_matmul: x must be bf16 or fp16");
    TORCH_CHECK(weight.scalar_type() == dtype, "ln_matmul: weight dtype must match x");
    TORCH_CHECK(gamma.scalar_type() == dtype && beta.scalar_type() == dtype,
                "ln_matmul: gamma/beta dtype must match x");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "ln_matmul: x/weight must be contiguous");
    TORCH_CHECK(gamma.is_contiguous() && beta.is_contiguous(), "ln_matmul: gamma/beta must be contiguous");

    const int64_t k = x.size(-1);
    const int64_t n = transpose_weight ? weight.size(0) : weight.size(1);
    const int64_t wK = transpose_weight ? weight.size(1) : weight.size(0);
    TORCH_CHECK(wK == k, "ln_matmul: K mismatch between x and weight, got ", k, " vs ", wK);
    TORCH_CHECK(k >= 128 && k % 64 == 0, "ln_matmul: K must be a multiple of 64 and >= 128, got ", k);
    TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == k && beta.dim() == 1 && beta.size(0) == k,
                "ln_matmul: gamma/beta must be 1-D of length K=", k);

    at::Tensor biasReal;
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_privateuseone(), "ln_matmul: bias must be a NPU device tensor");
        TORCH_CHECK(bias->scalar_type() == at::kFloat, "ln_matmul: bias must be fp32");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == n, "ln_matmul: bias must be 1-D of length N=", n);
        TORCH_CHECK(bias->is_contiguous(), "ln_matmul: bias must be contiguous");
        biasReal = bias.value();
    } else {
        biasReal = at::Tensor();
    }

    auto outSizes = x.sizes().vec();
    outSizes.back() = n;
    at::Tensor y = at::empty(outSizes, x.options());
    if (x.numel() == 0) {
        return y;
    }

    EXEC_NPU_CMD(aclnnLNMatmul, x, weight, biasReal, gamma, beta, transpose_weight, y);
    return y;
}

}  // namespace ascend_kernel
