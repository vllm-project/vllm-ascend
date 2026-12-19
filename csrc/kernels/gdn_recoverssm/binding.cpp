// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace vllm_ascend {
namespace gdn_verify {
void gdn_recoverssm_verify_launch(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* a, uint8_t* b,
                                  uint8_t* logs, uint8_t* bias, uint8_t* state, uint8_t* pages, uint8_t* out,
                                  uint8_t* replay, uint8_t* scratch, int rows, int64_t ss, int64_t sr, int blocks,
                                  uint8_t* starts, int si, int sa, int sb, int so, int nt, int npages, int flags);
}
namespace gdn_commit {
void gdn_recoverssm_commit_launch(void* stream, uint8_t* states, uint8_t* ss, uint8_t* records, uint8_t* rs,
                                  uint8_t* src, uint8_t* counts, uint8_t* dst, uint8_t* boundary, uint8_t* prefixes,
                                  int batch, int layers, int si, int pages);
}

namespace {
using Tensor = at::Tensor;

uint8_t* address(const Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); }

void check_cache(const Tensor& state, const Tensor& replay) {
  TORCH_CHECK(state.device().type() == c10::DeviceType::PrivateUse1 && state.device() == replay.device() &&
                  state.scalar_type() == at::kFloat && replay.scalar_type() == at::kFloat && state.dim() == 4 &&
                  state.size(0) > 0 && state.size(0) <= INT32_MAX &&
                  state.sizes().slice(1) == at::IntArrayRef({32, 128, 128}) &&
                  state.strides().slice(1) == at::IntArrayRef({16384, 128, 1}) && state.stride(0) >= 32 * 16384 &&
                  replay.sizes() == at::IntArrayRef({state.size(0), 32, 6, 257}) &&
                  replay.strides().slice(1) == at::IntArrayRef({1542, 257, 1}) && replay.stride(0) >= 32 * 1542,
              "Invalid GDN six-position checkpoint or replay layout");
}

void verify(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a, const Tensor& b, const Tensor& logs,
            const Tensor& bias, const Tensor& state, const Tensor& pages, const Tensor& starts, const Tensor& out,
            const Tensor& replay) {
  check_cache(state, replay);
  const c10::DeviceGuard guard(state.device());
  const auto rows = pages.numel();
  TORCH_CHECK(rows > 0 && rows <= 64 && pages.dim() == 1 && pages.stride(0) <= INT32_MAX / 64 && starts.dim() == 1 &&
                  starts.is_contiguous() && starts.numel() == rows + 1 && pages.scalar_type() == at::kInt &&
                  starts.scalar_type() == at::kInt && q.dim() == 4,
              "Invalid GDN request metadata");
  const auto tokens = q.size(1);
  TORCH_CHECK(tokens > 0 && tokens <= rows * 6, "Invalid GDN verification token count");
  for (auto x : {&q, &k, &v, &a, &b, &logs, &bias, &pages, &starts, &out}) {
    TORCH_CHECK(x->device() == state.device(), "GDN tensors must share a device");
  }
  for (auto x : {&q, &k, &v, &out}) {
    const auto heads = (x == &q || x == &k) ? 8 : 32;
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->sizes() == at::IntArrayRef({1, tokens, heads, 128}) &&
                    x->stride(3) == 1 && x->stride(2) == 128 &&
                    (x == &out ? (x->stride(1) >= 4096 && x->stride(1) <= 65536 && x->stride(1) % 16 == 0)
                               : x->stride(1) == 6144),
                "Invalid GDN Q/K/V or output layout");
  }
  for (auto x : {&a, &b}) {
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->sizes() == at::IntArrayRef({tokens, 32}) && x->stride(1) == 1 &&
                    x->stride(0) >= 32 && x->stride(0) <= 65536 && x->stride(0) % 16 == 0,
                "Invalid GDN gate layout");
  }
  for (auto x : {&logs, &bias}) {
    TORCH_CHECK(
        (x->scalar_type() == at::kBFloat16 || x->scalar_type() == at::kFloat) && x->numel() == 32 && x->is_contiguous(),
        "Invalid GDN log or bias");
  }
  // One slot per key head: 16x128 packed input, 16x16 Gram and four 16x128 projections.
  constexpr int slot = 16 * 128 + 16 * 16 + 4 * 16 * 128;
  auto scratch = at::empty({rows * 8 * slot}, state.options());
  int flags = (logs.scalar_type() == at::kBFloat16 ? 1 : 0) | (bias.scalar_type() == at::kBFloat16 ? 2 : 0);
  gdn_verify::gdn_recoverssm_verify_launch(c10_npu::getCurrentNPUStream().stream(), address(q), address(k), address(v),
                                           address(a), address(b), address(logs), address(bias), address(state),
                                           address(pages), address(out), address(replay), address(scratch), rows,
                                           state.stride(0), replay.stride(0), 24, address(starts), pages.stride(0),
                                           a.stride(0), b.stride(0), out.stride(1), tokens, state.size(0), flags);
}

// The caller owns all layers in the device address table, exactly as for Triton commit.
void commit(const Tensor& state, const Tensor& replay, const Tensor& table, const Tensor& src, const Tensor& lengths,
            const Tensor& dst, const Tensor& boundary, const Tensor& prefixes) {
  check_cache(state, replay);
  const c10::DeviceGuard guard(state.device());
  const auto rows = src.numel();
  TORCH_CHECK(table.device() == state.device() && table.scalar_type() == at::kLong && table.dim() == 3 &&
                  table.size(0) == 2 && table.size(1) == 2 && table.size(2) > 0 && table.size(2) <= 1024 &&
                  table.is_contiguous(),
              "Invalid GDN layer address table");
  TORCH_CHECK(rows >= 2 && rows <= 64 && src.stride(0) <= INT32_MAX / 64, "Invalid GDN commit batch");
  for (auto x : {&src, &lengths, &dst, &boundary, &prefixes}) {
    TORCH_CHECK(x->device() == state.device() && x->scalar_type() == at::kInt && x->dim() == 1 && x->numel() >= rows &&
                    (x == &src || x->is_contiguous()),
                "Invalid GDN commit plan");
  }
  const auto layers = table.size(2);
  auto base = address(table);
  const auto pitch = layers * sizeof(int64_t);
  gdn_commit::gdn_recoverssm_commit_launch(
      c10_npu::getCurrentNPUStream().stream(), base, base + pitch, base + 2 * pitch, base + 3 * pitch, address(src),
      address(lengths), address(dst), address(boundary), address(prefixes), rows, layers, src.stride(0), state.size(0));
}
// Only preallocated buffers are mutated, so Meta needs no output allocation.
void verify_meta(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                 const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&) {}
void commit_meta(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                 const Tensor&, const Tensor&) {}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "gdn_recoverssm_verify6(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor logs, Tensor bias, "
      "Tensor state, Tensor pages, Tensor starts, Tensor(a!) out, Tensor(b!) replay) -> ()");
  m.impl("gdn_recoverssm_verify6", c10::DispatchKey::PrivateUse1, &verify);
  m.impl("gdn_recoverssm_verify6", c10::DispatchKey::Meta, &verify_meta);
  m.def(
      "gdn_recoverssm_commit6(Tensor(a!) state, Tensor replay, Tensor table, Tensor src, Tensor lengths, Tensor dst, "
      "Tensor boundary, Tensor prefixes) -> ()");
  m.impl("gdn_recoverssm_commit6", c10::DispatchKey::PrivateUse1, &commit);
  m.impl("gdn_recoverssm_commit6", c10::DispatchKey::Meta, &commit_meta);
}
}  // namespace vllm_ascend
