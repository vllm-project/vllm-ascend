// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include <tuple>
#include "fast_attn_res.h"

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor, Tensor> fastAttnResFwd(
    const Tensor& prefix,
    const c10::optional<Tensor>& addend1,
    Tensor& bank,
    const Tensor& proj,
    const Tensor& gamma,
    double normEps,
    int64_t valid,
    const c10::optional<Tensor>& outGamma,
    double outEps,
    int64_t writeIdx,
    bool returnMaterialized,
    bool mix,
    const c10::optional<Tensor>& addend2,
    bool concatAddends)
{
    TORCH_CHECK(prefix.dim() == 2 && prefix.scalar_type() == at::kBFloat16,
                "fast_attn_res_fwd: prefix must be 2D bfloat16 [T, H]");
    TORCH_CHECK(bank.is_contiguous() && bank.dim() == 3, "fast_attn_res_fwd: bank must be contiguous 3D");
    const int64_t T = prefix.size(0);
    const int64_t H = prefix.size(1);
    TORCH_CHECK(H % 128 == 0, "fast_attn_res_fwd: H must be a multiple of 128");
    TORCH_CHECK(valid >= 0 && valid <= 8, "fast_attn_res_fwd: valid must be in [0, 8]");

    c10_npu::NPUGuard guard(prefix.device());
    Tensor prefixC = prefix.contiguous();
    Tensor bankC = bank;
    Tensor projC = proj.contiguous();
    Tensor gammaC = gamma.contiguous();
    Tensor add1C = (addend1.has_value() && addend1->defined()) ? addend1->contiguous() : Tensor();
    Tensor add2C = (addend2.has_value() && addend2->defined()) ? addend2->contiguous() : Tensor();
    Tensor ogamC = (outGamma.has_value() && outGamma->defined()) ? outGamma->contiguous() : Tensor();

    if (concatAddends) {
        TORCH_CHECK(add1C.defined() && add2C.defined() &&
                        add1C.size(1) * 2 == H && add2C.size(1) * 2 == H,
                    "fast_attn_res_fwd: concat_addends requires addend1 and addend2 of width H/2");
    }
    const int64_t numSlots = bankC.size(1);
    Tensor output = at::empty({T, H}, prefixC.options());
    Tensor prefixOut = at::empty({T, H}, prefixC.options());
    Tensor materialized = returnMaterialized
        ? at::empty({T, H}, prefixC.options())
        : at::empty({0}, prefixC.options());
    if (T == 0) {
        return std::make_tuple(output, prefixOut, materialized);
    }

    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t blk = static_cast<uint32_t>(std::min<int64_t>(T, 64));
    const int32_t validI = static_cast<int32_t>(valid);
    const int32_t widxI = static_cast<int32_t>(writeIdx);
    const int32_t smatI = returnMaterialized ? 1 : 0;
    const int32_t mixI = mix ? 1 : 0;
    const int32_t catI = concatAddends ? 1 : 0;
    const float nepsF = static_cast<float>(normEps);
    const float oepsF = static_cast<float>(outEps);

    at_npu::native::OpCommand::RunOpApiV2(
        "FastAttnResFwd",
        [stream, blk, prefixC, add1C, add2C, bankC, projC, gammaC, ogamC,
         output, prefixOut, materialized,
         T, H, numSlots, validI, widxI, smatI, mixI, catI, nepsF, oepsF]() -> int {
            return launch_fast_attn_res_fwd(
                stream.stream(false), blk,
                prefixC.data_ptr(),
                add1C.defined() ? add1C.data_ptr() : nullptr,
                add2C.defined() ? add2C.data_ptr() : nullptr,
                bankC.data_ptr(),
                projC.data_ptr(),
                gammaC.data_ptr(),
                ogamC.defined() ? ogamC.data_ptr() : nullptr,
                output.data_ptr(),
                prefixOut.data_ptr(),
                smatI ? materialized.data_ptr() : nullptr,
                T, H, numSlots,
                validI, widxI, smatI, mixI, catI,
                nepsF, oepsF);
        });
    return std::make_tuple(output, prefixOut, materialized);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "fast_attn_res_fwd("
        "Tensor prefix, Tensor? addend1, Tensor(a!) bank, Tensor proj, Tensor gamma, "
        "float norm_eps, int valid, Tensor? out_gamma=None, float out_eps=1e-6, "
        "int write_idx=-1, bool return_materialized=False, bool mix=True, "
        "Tensor? addend2=None, bool concat_addends=False) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("fast_attn_res_fwd", &fastAttnResFwd);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("fast_attn_res_fwd",
           [](const Tensor& prefix, const c10::optional<Tensor>&, Tensor&, const Tensor&, const Tensor&,
              double, int64_t, const c10::optional<Tensor>&, double, int64_t, bool returnMaterialized,
              bool, const c10::optional<Tensor>&, bool) {
               Tensor out = at::empty_like(prefix);
               Tensor pref = at::empty_like(prefix);
               Tensor mat = returnMaterialized ? at::empty_like(prefix) : at::empty({0}, prefix.options());
               return std::make_tuple(out, pref, mat);
           });
}
