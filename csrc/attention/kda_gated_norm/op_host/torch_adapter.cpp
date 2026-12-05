// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include "../op_kernel/fused_transpose_gated_rmsnorm.h"

namespace {
using at::Tensor;

Tensor fusedTransposeGatedRmsnormImpl(const Tensor& x, const Tensor& receivedGate, const Tensor& weight,
                                      int64_t numActualTokens, double eps, bool isSilu, const Tensor& out) {
  TORCH_CHECK(receivedGate.dim() == 4 && receivedGate.scalar_type() == at::kBFloat16,
              "fused_transpose_gated_rmsnorm expects 4D bfloat16 received_gate [tp, cap, rank_heads, 128]");
  const int64_t tpSize = receivedGate.size(0);
  const int64_t capacity = receivedGate.size(1);
  const int64_t rankHeads = receivedGate.size(2);
  const int64_t headDim = receivedGate.size(3);
  TORCH_CHECK(headDim == 128 && tpSize > 0 && capacity >= 0 && rankHeads > 0 && rankHeads <= 12,
              "fused_transpose_gated_rmsnorm unsupported gate shape");
  TORCH_CHECK(receivedGate.device().type() == c10::DeviceType::PrivateUse1 &&
                  x.device() == receivedGate.device() && weight.device() == receivedGate.device(),
              "fused_transpose_gated_rmsnorm expects x, received_gate and weight on the same NPU device");
  // Device token partitioning uses int32, and the 2D x copy stores its stride in 32-byte blocks.
  const int64_t width = rankHeads * headDim;
  TORCH_CHECK(capacity <= std::numeric_limits<int32_t>::max() - 64 &&
                  tpSize - 1 <= std::numeric_limits<uint16_t>::max() / (width / 16),
              "fused_transpose_gated_rmsnorm gate shape exceeds kernel limits");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "fused_transpose_gated_rmsnorm expects bfloat16 x");
  TORCH_CHECK(numActualTokens >= 0 && numActualTokens <= capacity,
              "fused_transpose_gated_rmsnorm invalid num_actual_tokens");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == 128 &&
                  (weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kBFloat16),
              "fused_transpose_gated_rmsnorm expects [128] fp32 or bf16 weight");

  c10_npu::NPUGuard guard(receivedGate.device());
  Tensor xContig = x.contiguous();
  const bool directlyStrided = out.defined() && tpSize == 1 && receivedGate.stride(3) == 1 &&
                               receivedGate.stride(2) == headDim && receivedGate.stride(1) >= width &&
                               receivedGate.stride(1) <= std::numeric_limits<int32_t>::max() / 2;
  Tensor gateTensor = directlyStrided ? receivedGate : receivedGate.contiguous();
  const int32_t gateStride =
      directlyStrided ? static_cast<int32_t>(receivedGate.stride(1)) : static_cast<int32_t>(width);
  Tensor wContig = weight.contiguous();
  TORCH_CHECK(xContig.numel() >= numActualTokens * tpSize * rankHeads * headDim,
              "fused_transpose_gated_rmsnorm x too small for num_actual_tokens");

  if (out.defined()) {
    TORCH_CHECK(tpSize == 1 && out.sizes() == receivedGate.sizes() && out.is_contiguous() &&
                    out.scalar_type() == at::kBFloat16 && out.device() == receivedGate.device(),
                "fused_transpose_gated_rmsnorm.out expects single-rank contiguous output matching received_gate");
    TORCH_CHECK(!out.is_alias_of(receivedGate) && !out.is_alias_of(weight),
                "fused_transpose_gated_rmsnorm.out output cannot alias gate or weight");
    // In the single-rank layout each block reads its input rows before
    // overwriting the same rows. Shifted aliases could overlap another block.
    TORCH_CHECK(!out.is_alias_of(xContig) || out.data_ptr() == xContig.data_ptr(),
                "fused_transpose_gated_rmsnorm.out input may only alias the output prefix");
  }
  Tensor sendBuf = out.defined() ? out : at::empty_like(gateTensor);
  if (capacity == 0) {
    return sendBuf;
  }

  int64_t chunksPerRank = std::min<int64_t>(capacity, std::max<int64_t>(1, 64 / tpSize));
  const int64_t tokPerChunk = (capacity + chunksPerRank - 1) / chunksPerRank;
  chunksPerRank = (capacity + tokPerChunk - 1) / tokPerChunk;
  const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(64, tpSize * chunksPerRank));

  auto stream = c10_npu::getCurrentNPUStream();

  const int32_t tpI = static_cast<int32_t>(tpSize);
  const int32_t capI = static_cast<int32_t>(capacity);
  const int32_t nActI = static_cast<int32_t>(numActualTokens);
  const int32_t rhI = static_cast<int32_t>(rankHeads);
  const int32_t cprI = static_cast<int32_t>(chunksPerRank);
  const int32_t tpcI = static_cast<int32_t>(tokPerChunk);
  const float epsF = static_cast<float>(eps);
  const int32_t siluI = isSilu ? 1 : 0;
  const int32_t wFp32I = (wContig.scalar_type() == at::kFloat) ? 1 : 0;

  at_npu::native::OpCommand::RunOpApiV2("FusedTransposeGatedRmsNorm", [=]() -> int {
    return launch_fused_transpose_gated_rmsnorm(stream.stream(false), blockDim, xContig.data_ptr(),
                                                gateTensor.data_ptr(), wContig.data_ptr(), sendBuf.data_ptr(), tpI,
                                                capI, nActI, rhI, cprI, tpcI, epsF, siluI, wFp32I, gateStride);
  });
  return sendBuf;
}

Tensor fusedTransposeGatedRmsnorm(const Tensor& x, const Tensor& gate, const Tensor& weight, int64_t tokens, double eps,
                                  bool isSilu) {
  return fusedTransposeGatedRmsnormImpl(x, gate, weight, tokens, eps, isSilu, Tensor());
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "fused_transpose_gated_rmsnorm.out(Tensor x, Tensor received_gate, Tensor weight, "
      "int num_actual_tokens, float eps, bool is_silu, Tensor(a!) out) -> Tensor(a!)");
  m.def(
      "fused_transpose_gated_rmsnorm("
      "Tensor x, Tensor received_gate, Tensor weight, int num_actual_tokens, float eps, bool is_silu) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
  m.impl("fused_transpose_gated_rmsnorm", &fusedTransposeGatedRmsnorm);
  m.impl("fused_transpose_gated_rmsnorm.out", &fusedTransposeGatedRmsnormImpl);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
  m.impl("fused_transpose_gated_rmsnorm.out",
         [](const Tensor&, const Tensor&, const Tensor&, int64_t, double, bool, const Tensor& out) { return out; });
  m.impl("fused_transpose_gated_rmsnorm", [](const Tensor&, const Tensor& receivedGate, const Tensor&, int64_t, double,
                                             bool) { return at::empty(receivedGate.sizes(), receivedGate.options()); });
}
