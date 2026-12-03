// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <tuple>
#include "fast_situ_mx_quant.h"

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor> fastSituMxQuant(
    const Tensor& x,
    const std::optional<Tensor>& groupList,
    int64_t groupListType,
    double beta,
    double linearBeta,
    bool activateLeft,
    int64_t tileRowsHint)
{
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
                "fast_situ_mx_quant requires contiguous 2D BF16 x");
    TORCH_CHECK(x.size(1) % 128 == 0,
                "fast_situ_mx_quant requires x.size(1) % 128 == 0");
    const int64_t mBuf = x.size(0);
    const int64_t nDim = x.size(1) / 2;
    const int64_t scCols = (nDim + 63) / 64;

    if (groupList.has_value()) {
        TORCH_CHECK(groupList->scalar_type() == at::kLong && groupList->is_contiguous(),
                    "fast_situ_mx_quant requires contiguous int64 group_list");
    }

    Tensor y = at::empty({mBuf, nDim}, x.options().dtype(at::kFloat8_e4m3fn));
    Tensor sc = at::empty({mBuf, scCols, 2}, x.options().dtype(at::kFloat8_e8m0fnu));
    if (mBuf == 0) {
        return std::make_tuple(y, sc);
    }

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream();

    const int64_t glLen = groupList.has_value() ? groupList->numel() : 0;
    const int64_t glT = groupList.has_value() ? groupListType : -1;
    const int32_t tileHint = static_cast<int32_t>(tileRowsHint);
    const float betaF = static_cast<float>(beta);
    const float lbF = static_cast<float>(linearBeta);
    const int32_t actLeft = activateLeft ? 1 : 0;

    // Capture all Tensor handles by value so storage stays alive until PTA TASK_QUEUE launches kernel
    Tensor xKeep = x;
    Tensor yKeep = y;
    Tensor scKeep = sc;
    std::optional<Tensor> glKeep = groupList;

    at_npu::native::OpCommand::RunOpApiV2("FastSituMxQuantV4", [=]() -> int {
        return launch_fast_situ_mx_quant_v4(
            stream.stream(false), 64,
            xKeep.data_ptr(), yKeep.data_ptr(), scKeep.data_ptr(),
            glKeep.has_value() ? glKeep->data_ptr() : nullptr,
            mBuf, nDim, glLen, glT, tileHint, betaF, lbF, actLeft);
    });
    return std::make_tuple(y, sc);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "fast_situ_mx_quant(Tensor x, Tensor? group_list=None, int group_list_type=-1, "
        "float beta=1.0, float linear_beta=0.1, bool activate_left=True, int tile_rows_hint=0) "
        "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("fast_situ_mx_quant", &fastSituMxQuant);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("fast_situ_mx_quant",
           [](const Tensor& x, const std::optional<Tensor>&, int64_t, double, double, bool, int64_t) {
               auto mBuf = x.sym_size(0);
               auto nDim = x.sym_size(1) / 2;
               auto scCols = (nDim + 63) / 64;
               auto y = at::empty_symint({mBuf, nDim}, x.options().dtype(at::kFloat8_e4m3fn));
               auto sc = at::empty_symint({mBuf, scCols, 2}, x.options().dtype(at::kFloat8_e8m0fnu));
               return std::make_tuple(y, sc);
           });
}
