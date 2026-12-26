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
                                  uint8_t* starts, int si, int sa, int sb, int so, int nt, int npages, int flags,
                                  int hk, int hv, int window, int sq, int sv);
}
namespace gdn_commit {
void gdn_recoverssm_commit_launch(void* stream, uint8_t* states, uint8_t* ss, uint8_t* records, uint8_t* rs,
                                  uint8_t* src, uint8_t* counts, uint8_t* dst, uint8_t* boundary, uint8_t* prefixes,
                                  int batch, int layers, int si, int pages, int heads, int window, int bf16);
}

namespace {
using Tensor = at::Tensor;

uint8_t* address(const Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); }

void check_cache(const Tensor& state, const Tensor& replay) {
  TORCH_CHECK(state.dim() == 4 && replay.dim() == 4, "Expected 4D GDN caches");
  auto heads = state.size(1), window = replay.size(2);
  TORCH_CHECK(state.device().type() == c10::DeviceType::PrivateUse1 && state.device() == replay.device() &&
                  (state.scalar_type() == at::kFloat || state.scalar_type() == at::kBFloat16) &&
                  replay.scalar_type() == at::kFloat && state.size(0) > 0 && state.size(0) <= INT32_MAX && heads > 0 &&
                  heads <= 512 && window >= 2 && window <= 8 && state.sizes().slice(2) == at::IntArrayRef({128, 128}) &&
                  state.strides().slice(1) == at::IntArrayRef({16384, 128, 1}) && state.stride(0) >= heads * 16384 &&
                  replay.sizes() == at::IntArrayRef({state.size(0), heads, window, 257}) &&
                  replay.strides().slice(1) == at::IntArrayRef({window * 257, 257, 1}) &&
                  replay.stride(0) >= heads * window * 257,
              "Invalid GDN checkpoint or replay layout");
}

void verify(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a, const Tensor& b, const Tensor& logs,
            const Tensor& bias, const Tensor& state, const Tensor& pages, const Tensor& starts, const Tensor& out,
            const Tensor& replay, int64_t blocks, const Tensor& scratch) {
  check_cache(state, replay);
  const c10::DeviceGuard guard(state.device());
  const auto rows = pages.numel();
  TORCH_CHECK(rows > 0 && rows <= INT32_MAX && pages.dim() == 1 && pages.stride(0) <= INT32_MAX / rows &&
                  starts.dim() == 1 && starts.is_contiguous() && starts.numel() == rows + 1 &&
                  pages.scalar_type() == at::kInt && starts.scalar_type() == at::kInt && q.dim() == 4,
              "Invalid GDN request metadata");
  constexpr int max_blocks = 24;
  TORCH_CHECK(blocks > 0 && blocks <= max_blocks, "Invalid GDN Verify block count");
  const auto tokens = q.size(1);
  const auto hk = q.size(2), hv = state.size(1), window = replay.size(2);
  TORCH_CHECK(hk > 0 && hk <= hv && hv % hk == 0 && rows * hv <= INT32_MAX - blocks && tokens > 0 &&
                  tokens <= rows * window && tokens <= INT32_MAX / 65536,
              "Invalid GDN head or token count");
  for (auto x : {&q, &k, &v, &a, &b, &logs, &bias, &pages, &starts, &out}) {
    TORCH_CHECK(x->device() == state.device(), "GDN tensors must share a device");
  }
  for (auto x : {&q, &k, &v, &out}) {
    const auto heads = (x == &q || x == &k) ? hk : hv;
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->sizes() == at::IntArrayRef({1, tokens, heads, 128}) &&
                    x->stride(3) == 1 && x->stride(2) == 128 && x->stride(1) >= heads * 128 && x->stride(1) <= 65536 &&
                    x->stride(1) % 16 == 0,
                "Invalid GDN Q/K/V or output layout");
  }
  TORCH_CHECK(q.stride(1) == k.stride(1), "GDN Q and K must have matching row strides");
  for (auto x : {&a, &b}) {
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->sizes() == at::IntArrayRef({tokens, hv}) && x->stride(1) == 1 &&
                    x->stride(0) >= hv && x->stride(0) <= 65536,
                "Invalid GDN gate layout");
  }
  for (auto x : {&logs, &bias}) {
    TORCH_CHECK(
        (x->scalar_type() == at::kBFloat16 || x->scalar_type() == at::kFloat) && x->numel() == hv && x->is_contiguous(),
        "Invalid GDN log or bias");
  }
  // Four projection slots and (only for BF16) two conversion slots per Cube.
  constexpr int slot = 16 * 128 + 16 * 16 + 4 * 16 * 128;
  const bool bf16 = state.scalar_type() == at::kBFloat16;
  const int elements = blocks * (4 * slot + (bf16 ? 2 * 4 * 128 * 128 : 0));
  TORCH_CHECK(scratch.device() == state.device() && scratch.scalar_type() == at::kFloat && scratch.is_contiguous() &&
                  scratch.numel() >= elements,
              "Invalid GDN workspace");
  int flags =
      (logs.scalar_type() == at::kBFloat16 ? 1 : 0) | (bias.scalar_type() == at::kBFloat16 ? 2 : 0) | (bf16 ? 4 : 0);
  gdn_verify::gdn_recoverssm_verify_launch(
      c10_npu::getCurrentNPUStream().stream(), address(q), address(k), address(v), address(a), address(b),
      address(logs), address(bias), address(state), address(pages), address(out), address(replay), address(scratch),
      rows, state.stride(0), replay.stride(0), blocks, address(starts), pages.stride(0), a.stride(0), b.stride(0),
      out.stride(1), tokens, state.size(0), flags, hk, hv, window, q.stride(1), v.stride(1));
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
  TORCH_CHECK(rows > 0 && rows <= (INT32_MAX - 40) / (2 * table.size(2) * state.size(1)) && src.dim() == 1 &&
                  src.stride(0) <= INT32_MAX / rows,
              "Invalid GDN commit batch");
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
      address(lengths), address(dst), address(boundary), address(prefixes), rows, layers, src.stride(0), state.size(0),
      state.size(1), replay.size(2), state.scalar_type() == at::kBFloat16);
}
// Only preallocated buffers are mutated, so Meta needs no output allocation.
void verify_meta(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                 const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t,
                 const Tensor&) {}
void commit_meta(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                 const Tensor&, const Tensor&) {}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "gdn_recoverssm_verify(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor logs, Tensor bias, "
      "Tensor state, Tensor pages, Tensor starts, Tensor(a!) out, Tensor(b!) replay, int blocks, Tensor(c!) scratch) "
      "-> ()");
  m.impl("gdn_recoverssm_verify", c10::DispatchKey::PrivateUse1, &verify);
  m.impl("gdn_recoverssm_verify", c10::DispatchKey::Meta, &verify_meta);
  m.def(
      "gdn_recoverssm_commit(Tensor(a!) state, Tensor replay, Tensor table, Tensor src, Tensor lengths, Tensor dst, "
      "Tensor boundary, Tensor prefixes) -> ()");
  m.impl("gdn_recoverssm_commit", c10::DispatchKey::PrivateUse1, &commit);
  m.impl("gdn_recoverssm_commit", c10::DispatchKey::Meta, &commit_meta);
}
}  // namespace vllm_ascend
