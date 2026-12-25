// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace vllm_ascend {
namespace gdn_commit {
void gdn_recoverssm_commit_launch(void* stream, uint8_t* states, uint8_t* ss, uint8_t* records, uint8_t* rs,
                                  uint8_t* src, uint8_t* counts, uint8_t* dst, uint8_t* boundary, uint8_t* prefixes,
                                  int batch, int layers, int si, int pages, int window);
}

namespace {
using Tensor = at::Tensor;

uint8_t* address(const Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); }

void check_cache(const Tensor& state, const Tensor& replay) {
  TORCH_CHECK(replay.dim() == 4, "Expected a four-dimensional GDN replay cache");
  const auto window = replay.size(2);
  TORCH_CHECK((window == 4 || window == 6 || window == 8) &&
                  state.device().type() == c10::DeviceType::PrivateUse1 && state.device() == replay.device() &&
                  state.scalar_type() == at::kFloat && replay.scalar_type() == at::kFloat && state.dim() == 4 &&
                  state.size(0) > 0 && state.size(0) <= INT32_MAX &&
                  state.sizes().slice(1) == at::IntArrayRef({32, 128, 128}) &&
                  state.strides().slice(1) == at::IntArrayRef({16384, 128, 1}) && state.stride(0) >= 32 * 16384 &&
                  replay.sizes() == at::IntArrayRef({state.size(0), 32, window, 257}) &&
                  replay.strides().slice(1) == at::IntArrayRef({(window * 257), 257, 1}) && replay.stride(0) >= 32 * (window * 257),
              "Invalid GDN checkpoint or replay layout");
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
  TORCH_CHECK(rows >= 2 && rows <= 128 && src.dim() == 1 && src.stride(0) <= INT32_MAX / 128, "Invalid GDN commit batch");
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
      address(lengths), address(dst), address(boundary), address(prefixes), rows, layers, src.stride(0), state.size(0), replay.size(2));
}
// Only preallocated buffers are mutated, so Meta needs no output allocation.
void commit_meta(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                 const Tensor&, const Tensor&) {}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "gdn_recoverssm_commit_a3(Tensor(a!) state, Tensor replay, Tensor table, Tensor src, Tensor lengths, Tensor dst, "
      "Tensor boundary, Tensor prefixes) -> ()");
  m.impl("gdn_recoverssm_commit_a3", c10::DispatchKey::PrivateUse1, &commit);
  m.impl("gdn_recoverssm_commit_a3", c10::DispatchKey::Meta, &commit_meta);
}
}  // namespace vllm_ascend
