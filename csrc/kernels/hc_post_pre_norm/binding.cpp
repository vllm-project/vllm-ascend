// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl_rt.h>
#include <algorithm>
#include <limits>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "aclrtlaunch_hc_post_pre_norm.h"

namespace {
constexpr int64_t kMaxLocalRows = 65536;
constexpr int kWidth = 5120;
constexpr int kChannels = 4;
constexpr int kMixes = 24;
// The activation kernel indexes typed GM pointers in elements using a signed int.
static_assert(kMaxLocalRows * kChannels * kWidth <= std::numeric_limits<int>::max());
using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

void check_tensor(const at::Tensor &tensor, at::Device device, at::ScalarType dtype, at::IntArrayRef shape) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous() &&
                    tensor.sizes() == shape,
                "Unexpected HC input: ", tensor.sizes(), ", expected ", shape);
}

Outputs run(const at::Tensor &a, const at::Tensor &r, const at::Tensor &ap, const at::Tensor &ac,
            const at::Tensor &am, const at::Tensor &weights, const at::Tensor &scales, const at::Tensor &base,
            const at::Tensor &gamma, double norm_eps, double hc_eps) {
    c10::DeviceGuard guard(a.device());
    constexpr int64_t cores = 20;
    // Device capabilities are constant across launches. Recheck when the host
    // thread moves to a different device.
    static thread_local int checked_device = -1;
    if (checked_device != a.device().index()) {
        int64_t vector_cores = 0;
        TORCH_CHECK(aclrtGetDeviceInfo(a.device().index(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector_cores) == ACL_SUCCESS &&
                        vector_cores == 2 * cores, "npu_hc_post_pre_norm requires 40 A3 Vector cores");
        checked_device = a.device().index();
    }
    auto n = a.size(0);
    TORCH_CHECK(n >= 1 && n <= kMaxLocalRows,
                "npu_hc_post_pre_norm supports 1..", kMaxLocalRows, " local rows");
    auto device = a.device();
    check_tensor(a, device, at::kBFloat16, {n, kWidth});
    check_tensor(r, device, at::kBFloat16, {n, kChannels, kWidth});
    check_tensor(ap, device, at::kFloat, {n, kChannels});
    check_tensor(ac, device, at::kFloat, {n, kChannels, kChannels});
    check_tensor(am, device, at::kFloat, {n, kChannels});
    check_tensor(weights, device, at::kFloat, {kMixes, kChannels * kWidth});
    check_tensor(scales, device, at::kFloat, {3});
    check_tensor(base, device, at::kFloat, {kMixes});
    check_tensor(gamma, device, at::kBFloat16, {kWidth});
    auto h = at::empty_like(r), y = at::empty_like(a);
    auto post = at::empty_like(ap), comb = at::empty_like(ac), pre = at::empty_like(am);
    // Upper bounds of the ping-pong activation tile, Cube partials, and per-row squared norms.
    auto groups = std::min(cores, (n + 255) / 256);
    if (cores / groups == 1)
        groups = cores;
    while (cores % groups)
        ++groups;
    auto m_tile = std::min<int64_t>(256, ((n + groups * 16 - 1) / (groups * 16)) * 16);
    auto k_groups = cores / groups;
    auto aligned_rows = ((n + 15) / 16) * 16;
    auto bytes = cores * 2 * m_tile * 1024 * 4 + k_groups * aligned_rows * (128 + 16) * 4 + 2048;
    auto scratch = at::empty({bytes}, a.options().dtype(at::kByte));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("HcPostPreNorm", [=]() -> int {
        return aclrtlaunch_hc_post_pre_norm(
            cores, stream, a.data_ptr(), r.data_ptr(), ap.data_ptr(), ac.data_ptr(), am.data_ptr(),
            weights.data_ptr(), scales.data_ptr(), base.data_ptr(), gamma.data_ptr(), h.data_ptr(),
            y.data_ptr(), post.data_ptr(), comb.data_ptr(), pre.data_ptr(), scratch.data_ptr(),
            n, cores, norm_eps, hc_eps);
    });
    return {h, y, post, comb, pre};
}
Outputs meta(const at::Tensor &a, const at::Tensor &r, const at::Tensor &ap, const at::Tensor &ac,
             const at::Tensor &am, const at::Tensor &, const at::Tensor &, const at::Tensor &,
             const at::Tensor &, double, double) {
    return {at::empty_like(r), at::empty_like(a), at::empty_like(ap), at::empty_like(ac), at::empty_like(am)};
}
} // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("npu_hc_post_pre_norm(Tensor attention, Tensor residual, Tensor attn_post, Tensor attn_comb, "
          "Tensor attn_pre, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor norm_weight, "
          "float norm_eps, float hc_eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) { m.impl("npu_hc_post_pre_norm", run); }
TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) { m.impl("npu_hc_post_pre_norm", meta); }
