#include <algorithm>
#include <torch/extension.h>
#include "aclnn_common.h"

namespace {
using OptionalTensor = c10::optional<at::Tensor>;

OptionalTensor output_slice(const at::Tensor& full, int64_t start, int64_t count)
{
    if (full.numel() == 0) {
        return c10::nullopt;
    }
    return full.narrow(1, start, count);
}

std::vector<at::Tensor> textgr_chunks(
    const at::Tensor& x, const at::Tensor& down, const at::Tensor& up,
    const OptionalTensor& gate, const OptionalTensor& gamma, int64_t channels,
    double eps, bool save_for_backward)
{
    TORCH_CHECK(x.dim() == 3 && x.size(0) == 1 && x.is_contiguous(),
                "expected contiguous [1, sequence, features]");
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1 && x.scalar_type() == at::kBFloat16,
                "expected A5 BF16 input");
    TORCH_CHECK(channels > 0 && x.size(2) % channels == 0 && down.dim() == 2,
                "invalid gated residual shape");
    const c10::OptionalDeviceGuard guard(x.device());
    const auto tokens = x.size(1);
    const auto options = x.options();
    auto mixed = at::empty({1, tokens, x.size(2) / channels}, options);
    auto inject = gate.has_value() ? at::empty({1, tokens, channels}, options) : at::empty({0}, options);
    auto inv_rms = save_for_backward ? at::empty({1, tokens, channels}, options.dtype(at::kFloat))
                                     : at::empty({0}, options.dtype(at::kFloat));
    auto down_pre = save_for_backward ? at::empty({1, tokens, down.size(0)}, options) : at::empty({0}, options);
    auto up_pre = save_for_backward ? at::empty(x.sizes(), options) : at::empty({0}, options);
    constexpr int64_t cap = 128;
    for (int64_t start = 0; start < tokens; start += cap) {
        const int64_t count = std::min(cap, tokens - start);
        auto input = x.narrow(1, start, count);
        auto result = mixed.narrow(1, start, count);
        auto inj = output_slice(inject, start, count);
        auto inv = output_slice(inv_rms, start, count);
        auto d = output_slice(down_pre, start, count);
        auto u = output_slice(up_pre, start, count);
        ACLNN_CMD(aclnnTextGatedResidual, input, down, up, gate, gamma, channels, eps,
                  save_for_backward, result, inj, inv, d, u);
    }
    return {mixed, inject, inv_rms, down_pre, up_pre};
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &textgr_chunks, "Execute the 128-row CANN forward directly into sequence outputs");
}
