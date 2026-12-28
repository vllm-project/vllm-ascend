// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <ATen/ATen.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "prepare.h"

namespace GdnPrepare {
using at::Tensor;
static uintptr_t Addr(const Tensor &x)
{
    return reinterpret_cast<uintptr_t>(x.data_ptr());
}

template<bool META>
static std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> PrepareInputs(
    const Tensor &qkvz, const Tensor &ba, int64_t hv)
{
    TORCH_CHECK(qkvz.dim() == 2 && ba.dim() == 2 && hv > 0 && hv <= 48, "Invalid GDN projection shape");
    const auto n = qkvz.size(0), width = qkvz.size(1) - hv * DIM;
    const auto key = width - hv * DIM;
    TORCH_CHECK(n <= UINT16_MAX && key > 0 && key % (2 * DIM) == 0 && (2 * hv * DIM) % key == 0 &&
                ba.size(0) == n && ba.size(1) == 2 * hv && ba.device() == qkvz.device() &&
                qkvz.scalar_type() == at::kBFloat16 && ba.scalar_type() == at::kBFloat16 &&
                qkvz.stride(1) == 1 && ba.stride(1) == 1, "Expected packed BF16 GDN QKVZ and BA");
    const auto opts = qkvz.options();
    auto qkv = at::empty({n, width}, opts);
    auto z = at::empty({n, hv, DIM}, opts);
    auto b = at::empty({n, hv}, opts);
    auto a = at::empty({n, hv}, opts);
    auto out = at::empty({n, hv, DIM}, opts);
    if constexpr (!META) {
        if (n) {
            c10_npu::NPUGuard guard(qkvz.device());
            Prepare t{Addr(qkvz), Addr(ba), Addr(qkv), Addr(z), Addr(b), Addr(a), Addr(out),
                      qkvz.stride(0) * 2, ba.stride(0) * 2, uint32_t(n), uint32_t(width * 2),
                      uint32_t(hv * DIM * 2), uint32_t(hv * 2)};
            auto stream = c10_npu::getCurrentNPUStream();
            at_npu::native::OpCommand::RunOpApiV2("GdnPrepareInputs", [stream, t]() -> int {
                LaunchPrepare(stream.stream(false), t);
                return 0;
            });
        }
    }
    return {qkv, z, b, a, out};
}

} // namespace GdnPrepare

TORCH_LIBRARY_FRAGMENT(vllm_ascend, m)
{
    using namespace GdnPrepare;
    m.def("gdn_ascendc_prepare(Tensor qkvz, Tensor ba, int hv) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.impl("gdn_ascendc_prepare", c10::DispatchKey::PrivateUse1, &PrepareInputs<false>);
    m.impl("gdn_ascendc_prepare", c10::DispatchKey::Meta, &PrepareInputs<true>);
}
