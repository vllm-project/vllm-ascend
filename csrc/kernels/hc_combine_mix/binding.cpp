// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#include <ATen/ATen.h>
#include <acl/acl_base.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_hc_combine_mix(
    void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, float);

namespace {
using Result = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

Result outputs(const at::Tensor& x)
{
    return {at::empty_like(x), at::empty({x.size(0), 2048}, x.options()),
            at::empty({x.size(0), 4}, x.options())};
}

Result combine_mix(const at::Tensor& x, const at::Tensor& block, const at::Tensor& scale,
                   const at::Tensor& down, const at::Tensor& up, const at::Tensor& gamma,
                   int64_t available_cores, double eps)
{
    const c10::OptionalDeviceGuard guard(x.device());
    const int64_t n = x.size(0);
    TORCH_CHECK(n >= 1024 && n <= 4096 && n % 4 == 0 && available_cores > 0 && available_cores <= 32,
                "Invalid HC launch dimensions");
    auto checked_nd = [&](const at::Tensor& a, at::IntArrayRef shape, at::ScalarType dtype) {
        TORCH_CHECK(a.device() == x.device() && a.sizes() == shape && a.scalar_type() == dtype &&
                        a.is_contiguous() && a.storage_offset() == 0,
                    "Invalid input for fused HC combine and mix");
        // FRACTAL_NZ can report contiguous logical strides. The kernel
        // addresses physical rows, so normalize blocked storage before launch.
        const auto format = at_npu::native::custom_ops::get_npu_format(a);
        return format == ACL_FORMAT_ND ? a : at_npu::native::custom_ops::npu_format_cast(a, ACL_FORMAT_ND);
    };
    auto x_nd = checked_nd(x, {n, 8192}, at::kBFloat16);
    auto block_nd = checked_nd(block, {n, 2048}, at::kBFloat16);
    auto scale_nd = checked_nd(scale, {n, 4}, at::kBFloat16);
    auto down_nd = checked_nd(down, {260, 8192}, at::kBFloat16);
    auto up_nd = checked_nd(up, {8192, 256}, at::kBFloat16);
    auto gamma_nd = checked_nd(gamma, {8192}, at::kFloat);
    const int64_t cores = std::min(available_cores, (n + 127) / 128);
    // Three normalized tiles, two down tiles, two C0 tiles per cube,
    // and one full-size up projection. The arch22 inference path uses BF16.
    const int64_t per_core = 128 * (3 * 8192 + 2 * 256 + 2 * 260);
    auto scratch = at::empty({cores * per_core + n * 8192}, x.options());
    auto [residual, mixed, inject] = outputs(x_nd);
    auto ptr = [](const at::Tensor& t) { return reinterpret_cast<uint8_t*>(t.data_ptr()); };
    auto stream = c10_npu::getCurrentNPUStream();
    auto submit = [=, r = residual, m = mixed, i = inject]() -> int {
        auto d = ptr(down_nd);
        launch_hc_combine_mix(stream.stream(false), ptr(x_nd), ptr(block_nd), ptr(scale_nd), d, ptr(up_nd),
                              d + 256 * 8192 * sizeof(at::BFloat16), ptr(gamma_nd),
                              ptr(r), ptr(m), ptr(i), ptr(scratch), n, cores, static_cast<float>(eps));
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("HcCombineMix", submit);
    return {residual, mixed, inject};
}
} // namespace

TORCH_LIBRARY(ascend_hc, m)
{
    m.def("combine_mix(Tensor x, Tensor block, Tensor scale, Tensor down, Tensor up, Tensor gamma, "
          "int cores, float eps) -> (Tensor, Tensor, Tensor)");
    m.impl("combine_mix", c10::DispatchKey::PrivateUse1, TORCH_FN(combine_mix));
    m.impl("combine_mix", c10::DispatchKey::Meta,
           [](const at::Tensor& x, const at::Tensor&, const at::Tensor&, const at::Tensor&,
              const at::Tensor&, const at::Tensor&, int64_t, double) { return outputs(x); });
}
