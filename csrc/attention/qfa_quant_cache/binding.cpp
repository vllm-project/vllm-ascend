// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_qfa_quant_cache(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                       uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                       uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t);

namespace {
using at::Tensor;
constexpr int64_t kDim = 256, kBlock = 128, kFragment = 32;

std::tuple<Tensor, Tensor> qfa_quant_cache_meta(const Tensor& q, const Tensor&, const Tensor&, const Tensor&,
                                                const Tensor&, const Tensor&, Tensor, Tensor, Tensor) {
  return {at::empty_symint(q.sym_sizes(), q.options().dtype(at::kChar)),
          at::empty_symint({q.sym_size(1), q.sym_size(0)}, q.options().dtype(at::kFloat))};
}

std::tuple<Tensor, Tensor> run_cache(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& scale,
                                           const Tensor& pages, const Tensor& offsets, Tensor kc, Tensor kd,
                                           Tensor vc, Tensor starts = {}, Tensor lengths = {}, Tensor packet = {},
                                           int64_t maxQ = 0, int64_t maxKv = 0, int64_t aic = 0) {
  TORCH_CHECK(q.dim() == 3, "Expected [T, H, D]");
  const auto heads = q.size(1);
  // DataCopyParams uses a uint16 stride in 32-byte units. BF16 reads have the larger stride.
  constexpr int64_t kMaxHeads = 1 + UINT16_MAX / (kDim * 2 / 32);
  TORCH_CHECK(heads > 0 && heads <= kMaxHeads, "Q head stride exceeds the DMA range");
  const auto n = q.size(0);
  const auto blocks = kc.size(0);
  const auto pitch = kc.stride(0);
  TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "Expected NPU tensors");
  const c10_npu::NPUGuard guard(q.device());
  TORCH_CHECK(n > 0 && n <= UINT32_MAX / (heads * kDim) && blocks > 0 && blocks <= UINT32_MAX,
              "Invalid token or page count");
  TORCH_CHECK(pitch >= 2 * kBlock * kDim + kBlock * 4 && pitch <= UINT32_MAX && pitch % kFragment == 0,
              "Invalid QFA packet pitch");
  auto check = [&](const Tensor& t, at::ScalarType dtype, at::IntArrayRef shape, bool contiguous = true) {
    TORCH_CHECK(t.device() == q.device() && t.scalar_type() == dtype && t.sizes() == shape &&
                    (!contiguous || t.is_contiguous()),
                "Unexpected QFA input, expected ", shape, " ", dtype, " on ", q.device());
  };
  check(q, at::kBFloat16, {n, heads, kDim});
  check(k, at::kBFloat16, {n, 1, kDim});
  check(v, at::kBFloat16, {n, 1, kDim});
  check(scale, at::kFloat, {1});
  const bool raw = !offsets.defined();
  if (raw) {
    TORCH_CHECK(pages.scalar_type() == at::kInt || pages.scalar_type() == at::kLong,
                "Expected int32 or int64 slot_mapping");
    check(pages, pages.scalar_type(), {n});
  } else {
    check(pages, at::kLong, {n});
    check(offsets, at::kLong, {n});
  }
  const uint32_t slotBytes = raw ? pages.element_size() : 0;
  for (const auto& t : {kc, vc}) {
    check(t, at::kChar, {blocks, 1, kDim / kFragment, kBlock, kFragment}, false);
    TORCH_CHECK(
        t.stride(0) == pitch && t.stride(2) == kBlock * kFragment && t.stride(3) == kFragment && t.stride(4) == 1,
        "Invalid PA_NZ strides");
  }
  check(kd, at::kFloat, {blocks, 1, kBlock, 1}, false);
  TORCH_CHECK(kd.stride(0) == pitch / 4 && kd.stride(2) == 1, "Invalid K descale strides");
  int64_t batch = 0;
  if (packet.defined()) {
    batch = starts.numel() - 1;
    TORCH_CHECK(batch > 0 && batch <= 256 && aic > 0 && aic <= 48 &&
                (maxQ == 1 || maxQ >= 32) && maxQ <= INT32_MAX && maxKv > 0 && maxKv <= 1048576,
                "Unsupported V6 planner geometry");
    check(starts, at::kInt, {batch + 1});
    check(lengths, at::kInt, {batch});
    check(packet, at::kInt, {8712});
  }
  auto out = at::empty(q.sizes(), q.options().dtype(at::kChar));
  auto descale = at::empty({heads, n}, q.options().dtype(at::kFloat));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("qfa_quant_cache");
  // Resolve storage on the submitting thread. Releasing Python-backed Tensor
  // references in the task queue callback can block on the GIL.
  auto ptr = [](const Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
  cmd.SetCustomHandler([stream, qp = ptr(q), kp = ptr(k), vp = ptr(v), sp = ptr(scale), pp = ptr(pages),
                        op = ptr(raw ? pages : offsets), outp = ptr(out), dp = ptr(descale), kcp = ptr(kc), kdp = ptr(kd),
                        vcp = ptr(vc), cu = batch ? ptr(starts) : nullptr, kv = batch ? ptr(lengths) : nullptr,
                        meta = batch ? ptr(packet) : nullptr, batch, maxQ, maxKv, aic, n, pitch, blocks, heads, slotBytes]() -> int {
    launch_qfa_quant_cache(stream, qp, kp, vp, sp, pp, op, outp, dp, kcp, kdp, vcp, n, pitch, blocks, heads, slotBytes,
                           cu, kv, meta, batch, maxQ, maxKv, aic);
    return 0;
  });
  cmd.Run();
  return {out, descale};
}

std::tuple<Tensor, Tensor> qfa_quant_cache(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& scale,
                                           const Tensor& pages, const Tensor& offsets, Tensor kc, Tensor kd, Tensor vc) {
  return run_cache(q, k, v, scale, pages, offsets, kc, kd, vc);
}

template <bool Meta>
std::tuple<Tensor, Tensor, Tensor> cache_plan(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& scale,
                                              const Tensor& slots, Tensor kc, Tensor kd, Tensor vc,
                                              const Tensor& starts, const Tensor& lengths,
                                              int64_t maxQ, int64_t maxKv, int64_t aic) {
  // Contiguous [2,4096] INT32 V6 tensor followed by two aligned length views.
  auto packet = at::empty({8712}, q.options().dtype(at::kInt));
  auto result = Meta ? qfa_quant_cache_meta(q, k, v, scale, slots, Tensor(), kc, kd, vc)
                     : run_cache(q, k, v, scale, slots, Tensor(), kc, kd, vc, starts, lengths, packet, maxQ, maxKv, aic);
  return {std::get<0>(result), std::get<1>(result), packet};
}

std::tuple<Tensor, Tensor> qfa_quant_cache_slots(const Tensor& q, const Tensor& k, const Tensor& v,
                                                 const Tensor& scale, const Tensor& slots, Tensor kc,
                                                 Tensor kd, Tensor vc) {
  return qfa_quant_cache(q, k, v, scale, slots, Tensor(), kc, kd, vc);
}

std::tuple<Tensor, Tensor> qfa_quant_cache_slots_meta(const Tensor& q, const Tensor& k, const Tensor& v,
                                                      const Tensor& scale, const Tensor& slots, Tensor kc,
                                                      Tensor kd, Tensor vc) {
  return qfa_quant_cache_meta(q, k, v, scale, slots, Tensor(), kc, kd, vc);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "qfa_quant_cache(Tensor q, Tensor k, Tensor v, Tensor scale, Tensor pages, Tensor offsets, "
      "Tensor(a!) k_cache, Tensor(a!) k_descale, Tensor(a!) v_cache) -> (Tensor, Tensor)");
  m.def(
      "qfa_quant_cache_slots(Tensor q, Tensor k, Tensor v, Tensor scale, Tensor slot_mapping, "
      "Tensor(a!) k_cache, Tensor(a!) k_descale, Tensor(a!) v_cache) -> (Tensor, Tensor)");
  m.def("qfa_quant_cache_plan_v6(Tensor q, Tensor k, Tensor v, Tensor scale, Tensor slot_mapping, "
        "Tensor(a!) k_cache, Tensor(a!) k_descale, Tensor(a!) v_cache, Tensor starts, Tensor lengths, "
        "int max_q, int max_kv, int aic) -> (Tensor, Tensor, Tensor)");
  m.impl("qfa_quant_cache_plan_v6", c10::DispatchKey::Meta, &cache_plan<true>);
  m.impl("qfa_quant_cache_plan_v6", c10::DispatchKey::PrivateUse1, &cache_plan<false>);
  m.impl("qfa_quant_cache_slots", c10::DispatchKey::Meta, &qfa_quant_cache_slots_meta);
  m.impl("qfa_quant_cache_slots", c10::DispatchKey::PrivateUse1, &qfa_quant_cache_slots);
  m.impl("qfa_quant_cache", c10::DispatchKey::Meta, &qfa_quant_cache_meta);
  m.impl("qfa_quant_cache", c10::DispatchKey::PrivateUse1, &qfa_quant_cache);
}
