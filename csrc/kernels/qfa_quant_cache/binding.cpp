// SPDX-License-Identifier: Apache-2.0
// Adapted from vllm-project/vllm-ascend#26937 for two local KV heads.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_qfa_quant_cache_16q2kv(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                       uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);

namespace {
using at::Tensor;
constexpr int64_t kDim = 256, kBlock = 128, kFragment = 32, kHeads = 16, kKvHeads = 2;

std::tuple<Tensor, Tensor> qfa_quant_cache_16q2kv_meta(const Tensor& q, const Tensor&, const Tensor&, const Tensor&,
                                                const Tensor&, const Tensor&, Tensor, Tensor, Tensor) {
  return {at::empty_symint(q.sym_sizes(), q.options().dtype(at::kChar)),
          at::empty_symint({q.sym_size(1), q.sym_size(0)}, q.options().dtype(at::kFloat))};
}

std::tuple<Tensor, Tensor> qfa_quant_cache_16q2kv(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& scale,
                                           const Tensor& pages, const Tensor& offsets, Tensor kc, Tensor kd,
                                           Tensor vc) {
  TORCH_CHECK(q.dim() == 3, "Expected [T, H, D]");
  const auto heads = kHeads;
  const auto n = q.size(0);
  const auto blocks = kc.size(0);
  const auto pitch = kc.stride(0);
  TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "Expected NPU tensors");
  const c10_npu::NPUGuard guard(q.device());
  TORCH_CHECK(n > 0 && n <= UINT32_MAX / (heads * kDim) && blocks > 0 && blocks <= UINT32_MAX,
              "Invalid token or page count");
  TORCH_CHECK(pitch >= kKvHeads * kBlock * (2 * kDim + sizeof(float)) && pitch <= UINT32_MAX && pitch % kFragment == 0,
              "Invalid QFA packet pitch");
  auto check = [&](const Tensor& t, at::ScalarType dtype, at::IntArrayRef shape, bool contiguous = true) {
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == dtype && t.sizes() == shape &&
                    (!contiguous || t.is_contiguous()),
                "Unexpected QFA input, expected ", shape, " ", dtype, " on ", q.device());
  };
  check(q, at::kBFloat16, {n, heads, kDim});
  check(k, at::kBFloat16, {n, kKvHeads, kDim});
  check(v, at::kBFloat16, {n, kKvHeads, kDim});
  check(scale, at::kFloat, {kKvHeads});
  check(pages, at::kLong, {n});
  check(offsets, at::kLong, {n});
  for (const auto& t : {kc, vc}) {
    check(t, at::kChar, {blocks, kKvHeads, kDim / kFragment, kBlock, kFragment}, false);
    TORCH_CHECK(
        t.stride(0) == pitch && t.stride(1) == kBlock * kDim && t.stride(2) == kBlock * kFragment && t.stride(3) == kFragment && t.stride(4) == 1,
        "Invalid PA_NZ strides");
  }
  check(kd, at::kFloat, {blocks, kKvHeads, kBlock, 1}, false);
  TORCH_CHECK(kd.stride(0) == pitch / 4 && kd.stride(1) == kBlock && kd.stride(2) == 1, "Invalid K descale strides");
  auto out = at::empty(q.sizes(), q.options().dtype(at::kChar));
  auto descale = at::empty({heads, n}, q.options().dtype(at::kFloat));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("qfa_quant_cache_16q2kv");
  // Resolve storage on the submitting thread. Releasing Python-backed Tensor
  // references in the task queue callback can block on the GIL.
  auto ptr = [](const Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
  cmd.SetCustomHandler([stream, qp = ptr(q), kp = ptr(k), vp = ptr(v), sp = ptr(scale), pp = ptr(pages),
                        op = ptr(offsets), outp = ptr(out), dp = ptr(descale), kcp = ptr(kc), kdp = ptr(kd),
                        vcp = ptr(vc), n, pitch, blocks]() -> int {
    launch_qfa_quant_cache_16q2kv(stream, qp, kp, vp, sp, pp, op, outp, dp, kcp, kdp, vcp, n, pitch, blocks);
    return 0;
  });
  cmd.Run();
  return {out, descale};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "qfa_quant_cache_16q2kv(Tensor q, Tensor k, Tensor v, Tensor scale, Tensor pages, Tensor offsets, "
      "Tensor(a!) k_cache, Tensor(a!) k_descale, Tensor(a!) v_cache) -> (Tensor, Tensor)");
  m.impl("qfa_quant_cache_16q2kv", c10::DispatchKey::Meta, &qfa_quant_cache_16q2kv_meta);
  m.impl("qfa_quant_cache_16q2kv", c10::DispatchKey::PrivateUse1, &qfa_quant_cache_16q2kv);
}
