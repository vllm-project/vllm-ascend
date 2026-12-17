// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
extern "C" void qfa_pcp_launch(void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                               uint8_t*, uint8_t*, uint8_t*, uint32_t);
using at::Tensor;
static std::tuple<Tensor, Tensor, Tensor> pack(const Tensor& q, const Tensor& k,
                                               const Tensor& v,
                                               const Tensor& scale) {
  auto n = q.size(0);
  TORCH_CHECK(
      n > 0 && n <= 4096 && q.device().type() == c10::DeviceType::PrivateUse1,
      "QFA stage1 invalid type/rows");
  const c10_npu::NPUGuard guard(q.device());
  for (auto x : {&q, &k, &v}) {
    TORCH_CHECK(x->device() == q.device() && x->is_contiguous() &&
                    x->scalar_type() == at::kBFloat16 && x->dim() == 3 &&
                    x->size(0) == n && x->size(1) == (x == &q ? 16 : 1) &&
                    x->size(2) == 256,
                "Expected BF16 Q[16] KV[1] D256");
  }
  TORCH_CHECK(scale.numel() == 1 && scale.scalar_type() == at::kFloat &&
                  scale.device() == q.device(),
              "Bad V scale");
  auto out = at::empty_like(q, q.options().dtype(at::kChar));
  auto d = at::empty({16, n}, q.options().dtype(at::kFloat));
  auto p = at::empty({n, 516}, q.options().dtype(at::kChar));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  auto ptr = [](const Tensor& x) {
    return static_cast<uint8_t*>(x.data_ptr());
  };
  at_npu::native::OpCommand cmd;
  cmd.Name("qfa_pcp_pack");
  cmd.SetCustomHandler([stream, a = ptr(q), b = ptr(k), c = ptr(v),
                        s = ptr(scale), o = ptr(out), t = ptr(d), r = ptr(p),
                        n]() -> int {
    qfa_pcp_launch(stream, a, b, c, s, o, t, r, n);
    return 0;
  });
  cmd.Run();
  return {out, d, p};
}
TORCH_LIBRARY(qfa_pcp, m) {
  m.def(
      "pack(Tensor q, Tensor k, Tensor v, Tensor scale) -> (Tensor, Tensor, "
      "Tensor)");
  m.impl("pack", c10::DispatchKey::PrivateUse1, &pack);
}
