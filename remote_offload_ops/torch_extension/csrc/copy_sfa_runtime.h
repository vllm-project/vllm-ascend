// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_reply.h"
#include <torch/extension.h>
#include <memory>
#include <vector>

namespace custom {
struct CopySfaFixture {
    at::Tensor context, replies, completions, profile;
    copy_sfa::ReplyView view{};
    int device = 0;
    bool residentInput = false;
    std::vector<at::Tensor> publication; // 异步 H2D 的 Host 源由 fixture 保活。
};
std::shared_ptr<const CopySfaFixture> GetCopySfaRuntime();
void BindCopySfaRuntime(pybind11::module& m);
void BindMirrorAicpu(pybind11::module& m);
} // namespace custom
