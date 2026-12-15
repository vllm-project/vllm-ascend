// SPDX-License-Identifier: Apache-2.0
// Use the same ACLNN operators as the offload frontend, with persistent output storage.
#include <torch/types.h>
#include <torch/library.h>
#include "aclnn_common.h"

namespace {
using at_npu::native::OpCommand;

void decode_kv_out(const at::Tensor& rms, const at::Tensor& weight, double epsilon,
                   const at::Tensor& rope, const at::Tensor& cos, const at::Tensor& sin,
                   at::Tensor k, at::Tensor v) {
    TORCH_CHECK(k.sizes() == rms.sizes() && v.sizes() == rope.sizes()
                && k.is_contiguous() && v.is_contiguous(), "invalid decode slot output layout");
    auto rstd = at::empty({rms.size(0), 1}, rms.options().dtype(at::kFloat));
    ACLNN_CMD(aclnnRmsNorm, rms, weight, epsilon, k, rstd);
    ACLNN_CMD(aclnnInterleaveRope, rope, cos, sin, v);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(kv_decode, m) {
    m.def("kv_out(Tensor rms, Tensor weight, float epsilon, Tensor rope, Tensor cos, Tensor sin, Tensor(a!) k, Tensor(b!) v) -> ()");
}
TORCH_LIBRARY_IMPL(kv_decode, PrivateUse1, m) { m.impl("kv_out", decode_kv_out); }
