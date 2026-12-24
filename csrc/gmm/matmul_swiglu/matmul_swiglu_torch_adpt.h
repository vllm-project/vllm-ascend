// SPDX-License-Identifier: Apache-2.0
/*
 * matmul_swiglu_torch_adpt.h — torch-side host for the fused
 * Matmul(gate_up) + SwiGLU aclnn custom op (Ascend 950).
 *
 *   torch.ops._C_ascend.matmul_swiglu(x, weight) -> y
 *     x      : (M, K)     bf16 ND
 *     weight : (N, K)     bf16 ND or K-outer FRACTAL_NZ [K/16,N/16,16,16],
 *                         gate/up tile-interleaved (N = 2 * Y.width)
 *     y      : (M, N/2)   bf16 ND,  y = silu(x @ gate^T) * (x @ up^T)
 *
 * Down projection is a separate aclnn MatMul by the caller (not fused here).
 */

#include <ATen/ATen.h>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace ascend_kernel {

at::Tensor matmul_swiglu(const at::Tensor& x, const at::Tensor& weight)
{
    TORCH_CHECK(x.is_privateuseone(), "matmul_swiglu: x must be a NPU device tensor");
    TORCH_CHECK(weight.is_privateuseone(), "matmul_swiglu: weight must be a NPU device tensor");
    TORCH_CHECK(x.dim() == 2, "matmul_swiglu: x must be 2-D (M, K)");
    TORCH_CHECK(weight.dim() == 2, "matmul_swiglu: weight must be 2-D (N, K)");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "matmul_swiglu: x must be bf16");
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "matmul_swiglu: weight must be bf16");

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    TORCH_CHECK(weight.size(1) == k, "matmul_swiglu: K mismatch between x and weight");
    TORCH_CHECK(k > 0 && k % 128 == 0, "matmul_swiglu: K must be a multiple of 128, got ", k);
    TORCH_CHECK(n > 0 && n % 256 == 0, "matmul_swiglu: N must be a multiple of 256, got ", n);

    auto dev = at::device(at::kPrivateUse1);
    at::Tensor y = at::empty({m, n / 2}, dev.dtype(at::kBFloat16));
    if (m == 0) {
        return y;
    }
    TORCH_CHECK(x.is_contiguous(), "matmul_swiglu: x must be contiguous");
    // Weight may be ND [N,K] or K-outer FRACTAL_NZ [K/16,N/16,16,16] (4-D NZ
    // storage). Format detection and validation happen in op_host tiling.

    EXEC_NPU_CMD(aclnnMatmulSwiglu, x, weight, y);
    return y;
}

}  // namespace ascend_kernel
