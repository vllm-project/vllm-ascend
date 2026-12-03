// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include "fast_meta.h"

namespace {
using at::Tensor;

constexpr int64_t kQmlaFastMetaSchedCols = 16384;

Tensor buildFastMeta(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads)
{
    const auto device = lengths.device();
    const int64_t requests = lengths.numel();
    TORCH_CHECK(lengths.scalar_type() == at::kInt && requests > 0, "qmla_fast_meta: invalid lengths");
    TORCH_CHECK(cu.scalar_type() == at::kInt && cu.numel() == requests + 1, "qmla_fast_meta: invalid cu");
    if (used.has_value() && used->defined()) {
        TORCH_CHECK(used->scalar_type() == at::kInt && used->numel() == requests, "qmla_fast_meta: invalid used");
    }
    c10_npu::NPUGuard guard(device);
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS &&
                cores > 0 && cores <= 64, "qmla_fast_meta: invalid cube core count");

    Tensor lenKeep = lengths.contiguous();
    Tensor cuKeep = cu.contiguous();
    Tensor usedKeep;
    if (used.has_value() && used->defined()) {
        usedKeep = used->contiguous();
    }
    Tensor schedKeep = at::empty({2, kQmlaFastMetaSchedCols}, lenKeep.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t reqU = static_cast<uint32_t>(requests);
    const uint32_t headsU = static_cast<uint32_t>(heads);
    const uint32_t coresU = static_cast<uint32_t>(cores);
    const uint32_t colsU = static_cast<uint32_t>(kQmlaFastMetaSchedCols);

    at_npu::native::OpCommand::RunOpApiV2(
        "QmlaFastMeta",
        [stream, lenKeep, cuKeep, usedKeep, schedKeep, reqU, headsU, coresU, colsU]() -> int {
            launch_qmla_fast_meta(
                stream.stream(false),
                static_cast<uint8_t*>(lenKeep.data_ptr()),
                static_cast<uint8_t*>(cuKeep.data_ptr()),
                usedKeep.defined() ? static_cast<uint8_t*>(usedKeep.data_ptr()) : nullptr,
                static_cast<uint8_t*>(schedKeep.data_ptr()),
                reqU, headsU, coresU, colsU);
            return 0;
        });
    return schedKeep;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("qmla_fast_meta(Tensor lengths, Tensor cu, Tensor? used, int heads) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("qmla_fast_meta", &buildFastMeta);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("qmla_fast_meta",
           [](const Tensor& lengths, const Tensor&, const c10::optional<Tensor>&, int64_t) {
               return at::empty({2, kQmlaFastMetaSchedCols}, lengths.options().dtype(at::kInt));
           });
}
