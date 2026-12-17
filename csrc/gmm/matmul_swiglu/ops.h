#ifndef MATMUL_SWIGLU_OPS_H
#define MATMUL_SWIGLU_OPS_H

#include <ATen/ATen.h>

namespace ascend_kernel {

// Fused Matmul(gate_up) + SwiGLU (Ascend 950).
//   x      : [M, K]   bf16 ND
//   weight : [N, K]   bf16 ND (gate;up tile-interleaved, N = 2 * Y.width)
//   returns y : [M, N/2] bf16 ND, y = silu(x @ gate^T) * (x @ up^T)
at::Tensor matmul_swiglu(const at::Tensor& x, const at::Tensor& weight);

}  // namespace ascend_kernel

#endif  // MATMUL_SWIGLU_OPS_H
