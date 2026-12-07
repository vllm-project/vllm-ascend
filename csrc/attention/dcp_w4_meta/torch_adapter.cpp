// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include "dcp_w4_meta.h"

namespace {
using at::Tensor;

// Meta dispatch has no device handle. Size for the maximum admitted 64 Cube cores.
int64_t scheduleCols(int64_t requests)
{
    return std::max<int64_t>(16384, 16 + requests * 3 * 64 * 16);
}

void dcpFastFlashMlaMetaOut(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads,
    Tensor& out)
{
    const auto device = lengths.device();
    const int64_t requests = lengths.numel();
    TORCH_CHECK(lengths.scalar_type() == at::kInt && requests > 0, "dcp_fast_flash_mla_meta: invalid lengths");
    TORCH_CHECK(cu.scalar_type() == at::kInt && cu.numel() == requests + 1, "dcp_fast_flash_mla_meta: invalid cu");
    if (used.has_value() && used->defined()) {
        TORCH_CHECK(used->scalar_type() == at::kInt && used->numel() == requests,
                    "dcp_fast_flash_mla_meta: invalid used");
    }

    c10_npu::NPUGuard guard(device);
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS &&
                cores > 0 && cores <= 64, "dcp_fast_flash_mla_meta: invalid cube core count");

    Tensor lKeep = lengths.contiguous();
    Tensor cKeep = cu.contiguous();
    Tensor uKeep = (used.has_value() && used->defined()) ? used->contiguous() : Tensor();
    TORCH_CHECK(out.device() == device && out.scalar_type() == at::kInt && out.is_contiguous() &&
                out.sizes() == at::IntArrayRef({2, scheduleCols(lengths.numel())}), "dcp_fast_flash_mla_meta: invalid schedule output");
    TORCH_CHECK(cu.device() == device && (!used.has_value() || !used->defined() || used->device() == device),
                "dcp_fast_flash_mla_meta: input device mismatch");
    Tensor sKeep = out;
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t reqU = static_cast<uint32_t>(requests);
    const uint32_t headsU = static_cast<uint32_t>(heads);
    const uint32_t coresU = static_cast<uint32_t>(cores);
    const uint32_t colsU = static_cast<uint32_t>(scheduleCols(lengths.numel()));

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpFastFlashMlaMeta",
        [stream, lKeep, cKeep, uKeep, sKeep, reqU, headsU, coresU, colsU]() -> int {
            launch_dcp_fast_flash_mla_meta(
                stream.stream(false),
                static_cast<uint8_t*>(lKeep.data_ptr()),
                static_cast<uint8_t*>(cKeep.data_ptr()),
                uKeep.defined() ? static_cast<uint8_t*>(uKeep.data_ptr()) : nullptr,
                static_cast<uint8_t*>(sKeep.data_ptr()),
                reqU, headsU, coresU, colsU);
            return 0;
        });
}

Tensor dcpFastFlashMlaMeta(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads)
{
    Tensor out = at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
    dcpFastFlashMlaMetaOut(lengths, cu, used, heads, out);
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("dcp_fast_flash_mla_meta(Tensor lengths, Tensor cu, Tensor? used, int heads) -> Tensor");
    m.def("dcp_fast_flash_mla_meta.out(Tensor lengths, Tensor cu, Tensor? used, int heads, *, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("dcp_fast_flash_mla_meta", &dcpFastFlashMlaMeta);
    m.impl("dcp_fast_flash_mla_meta.out", &dcpFastFlashMlaMetaOut);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("dcp_fast_flash_mla_meta.out", [](const Tensor&, const Tensor&, const c10::optional<Tensor>&, int64_t, Tensor&) {});
    m.impl("dcp_fast_flash_mla_meta",
           [](const Tensor& lengths, const Tensor&, const c10::optional<Tensor>&, int64_t) {
               return at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
           });
}
