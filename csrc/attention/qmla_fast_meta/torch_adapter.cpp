// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include "fast_meta.h"

namespace {
using at::Tensor;

// Meta dispatch has no device handle. Size for the maximum admitted 64 Cube cores.
int64_t scheduleCols(int64_t requests)
{
    return std::max<int64_t>(16384, 16 + requests * 3 * 64 * 16);
}

template <bool GroupRequests>
void launchFastMeta(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads,
    const Tensor& out)
{
    const auto device = lengths.device();
    const int64_t requests = lengths.numel();
    TORCH_CHECK(lengths.dim() == 1 && lengths.scalar_type() == at::kInt && requests > 0 && requests <= 65535,
                "qmla_fast_meta: invalid lengths");
    TORCH_CHECK(cu.device() == device && cu.scalar_type() == at::kInt && cu.sizes() == at::IntArrayRef({requests + 1}),
                "qmla_fast_meta: invalid cu");
    c10_npu::NPUGuard guard(device);
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS &&
                cores > 0 && cores <= 64, "qmla_fast_meta: invalid cube core count");

    Tensor lenKeep = lengths.contiguous();
    Tensor cuKeep = cu.contiguous();
    Tensor usedKeep;
    if (used.has_value() && used->defined()) {
        TORCH_CHECK(used->device() == device && used->scalar_type() == at::kInt && used->sizes() == lengths.sizes(),
                    "qmla_fast_meta: invalid used");
        usedKeep = used->contiguous();
    }
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t reqU = static_cast<uint32_t>(requests);
    // A zero section count asks the device to group the live request prefix.
    const uint32_t sections = GroupRequests ? 0U : reqU;
    const uint32_t headsU = static_cast<uint32_t>(heads);
    const uint32_t coresU = static_cast<uint32_t>(cores);
    const uint32_t colsU = static_cast<uint32_t>(out.size(1));

    at_npu::native::OpCommand::RunOpApiV2(
        "QmlaFastMeta",
        [stream, lenKeep, cuKeep, usedKeep, out, reqU, headsU, coresU, colsU, sections]() -> int {
            launch_qmla_fast_meta(
                stream.stream(false),
                static_cast<uint8_t*>(lenKeep.data_ptr()),
                static_cast<uint8_t*>(cuKeep.data_ptr()),
                usedKeep.defined() ? static_cast<uint8_t*>(usedKeep.data_ptr()) : nullptr,
                static_cast<uint8_t*>(out.data_ptr()),
                reqU, headsU, coresU, colsU, sections);
            return 0;
        });
}

template <bool GroupRequests>
Tensor buildFastMeta(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads)
{
    Tensor out = at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
    launchFastMeta<GroupRequests>(lengths, cu, used, heads, out);
    return out;
}

template <bool GroupRequests>
void buildFastMetaOut(
    const Tensor& lengths, const Tensor& cu, const c10::optional<Tensor>& used, int64_t heads, Tensor& out)
{
    TORCH_CHECK(out.device() == lengths.device() && out.scalar_type() == at::kInt && out.is_contiguous() &&
                out.sizes() == at::IntArrayRef({2, scheduleCols(lengths.numel())}), "qmla_fast_meta: invalid schedule output");
    launchFastMeta<GroupRequests>(lengths, cu, used, heads, out);
}

Tensor inferSchedule(const Tensor& lengths, const Tensor&, const c10::optional<Tensor>&, int64_t)
{
    return at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
}

void inferScheduleOut(const Tensor&, const Tensor&, const c10::optional<Tensor>&, int64_t, Tensor&)
{
    // The caller owns the graph-stable output buffer.
}

}  // namespace

// Both interfaces describe the same schedule. DCP consumes the local lengths on each rank.
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("qmla_fast_meta(Tensor lengths, Tensor cu, Tensor? used, int heads) -> Tensor");
    m.def("qmla_fast_meta.out(Tensor lengths, Tensor cu, Tensor? used, int heads, *, Tensor(a!) out) -> ()");
    m.def("dcp_fast_flash_mla_meta(Tensor lengths, Tensor cu, Tensor? used, int heads) -> Tensor");
    m.def("dcp_grouped_fast_flash_mla_meta(Tensor lengths, Tensor cu, Tensor? used, int heads) -> Tensor");
    m.def("dcp_fast_flash_mla_meta.out(Tensor lengths, Tensor cu, Tensor? used, int heads, *, Tensor(a!) out) -> ()");
    m.def("dcp_grouped_fast_flash_mla_meta.out(Tensor lengths, Tensor cu, Tensor? used, int heads, *, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("qmla_fast_meta", &buildFastMeta<false>);
    m.impl("qmla_fast_meta.out", &buildFastMetaOut<false>);
    m.impl("dcp_fast_flash_mla_meta", &buildFastMeta<false>);
    m.impl("dcp_grouped_fast_flash_mla_meta", &buildFastMeta<true>);
    m.impl("dcp_fast_flash_mla_meta.out", &buildFastMetaOut<false>);
    m.impl("dcp_grouped_fast_flash_mla_meta.out", &buildFastMetaOut<true>);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("qmla_fast_meta", &inferSchedule);
    m.impl("qmla_fast_meta.out", &inferScheduleOut);
    m.impl("dcp_fast_flash_mla_meta", &inferSchedule);
    m.impl("dcp_grouped_fast_flash_mla_meta", &inferSchedule);
    m.impl("dcp_fast_flash_mla_meta.out", &inferScheduleOut);
    m.impl("dcp_grouped_fast_flash_mla_meta.out", &inferScheduleOut);
}
