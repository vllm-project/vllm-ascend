// SPDX-License-Identifier: Apache-2.0
#include "moonep_home_gmm_torch_adpt.h"
#include "moonep_gmm2_tensor_list.h"

#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "torch_npu/csrc/aten/CustomFunctions.h"

namespace ascend_moonep::ops {

void GroupedMatmulOut(const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& weight_scale,
                      const std::optional<at::Tensor>& x_scale, const std::optional<at::Tensor>& bias,
                      const at::Tensor& counts, at::Tensor& out)
{
    const c10::OptionalDeviceGuard device_guard(x.device());
    const bool mx = weight_scale.has_value();
    TORCH_CHECK(mx == x_scale.has_value(), "MXFP4 GMM2 needs both weight and activation scales");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 3 && counts.dim() == 1 && out.dim() == 2,
                "Expected matrix activations and output, grouped weights and per-expert counts");
    TORCH_CHECK(x.device() == out.device() && weight.device() == x.device() && counts.device() == x.device() &&
                    counts.scalar_type() == at::kLong && counts.numel() == weight.size(0),
                "GMM2 tensors and per-expert counts must be on the same device");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == x.size(0),
                "GMM2 destination must be a contiguous BF16 matrix with the input row capacity");
    TORCH_CHECK(mx ? (x.scalar_type() == at::kFloat8_e4m3fn && weight.element_size() == 1)
                   : (x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16),
                "Expected BF16 or MXFP8 activation and packed MXFP4 weights");
    const int64_t k = x.size(1), n = out.size(1);
    const bool valid_weight_shape = mx ? ((k % 2 == 0 && weight.size(1) == k / 2 && weight.size(2) == n) ||
                                          (n % 2 == 0 && weight.size(1) == k && weight.size(2) == n / 2))
                                       : (weight.size(1) == k && weight.size(2) == n);
    TORCH_CHECK(valid_weight_shape, "Grouped weight dimensions must match GMM2 input and output");
    at::assert_no_overlap(out, x);
    at::assert_no_overlap(out, weight);
    if (mx) {
        TORCH_CHECK(weight_scale->device() == x.device() && x_scale->device() == x.device() &&
                        weight_scale->element_size() == 1 && x_scale->element_size() == 1 &&
                        !bias.has_value(),
                    "MXFP4 GMM2 needs device-local E8M0 scales and no bias");
    } else if (bias) {
        TORCH_CHECK(bias->device() == x.device() && bias->scalar_type() == at::kFloat,
                    "BF16 GMM2 bias must be device-local FP32");
    }
    const int64_t format = at_npu::native::custom_ops::get_npu_format(weight);
    const bool nz = format == ACL_FORMAT_FRACTAL_NZ || format == ACL_FORMAT_FRACTAL_NZ_C0_2 ||
                    format == ACL_FORMAT_FRACTAL_NZ_C0_4 || format == ACL_FORMAT_FRACTAL_NZ_C0_16;
    at::TensorList empty;
    at::TensorList result(out);
    const auto optional_list = [](const std::optional<at::Tensor>& t) {
        return t ? at::TensorList(*t) : at::TensorList();
    };
    detail::TypedTensorList input{at::TensorList(x), mx ? ACL_FLOAT8_E4M3FN : ACL_BF16};
    detail::TypedTensorList weights{at::TensorList(weight), mx ? ACL_FLOAT4_E2M1 : ACL_BF16};
    detail::TypedTensorList scale{empty, ACL_UINT64};
    detail::TypedTensorList per_token_scale{optional_list(x_scale), mx ? ACL_FLOAT8_E8M0 : ACL_FLOAT};
    auto antiquant = optional_list(weight_scale);
    detail::TypedTensorList antiquant_scale{antiquant, mx ? ACL_FLOAT8_E8M0 : ACL_FLOAT16};
    auto biases = optional_list(bias);
    constexpr int64_t split_item = 2, group_type = 0, group_list_type = 1, act_type = 0;
    at::IntArrayRef tuning;
    if (nz) {
        // Use the same ACLNN entry as torch_npu.npu_grouped_matmul with NZ weights.
        constexpr int64_t quant_per_group_size = 0;
        EXEC_NPU_CMD(aclnnGroupedMatmulWeightNz, input, weights, biases, scale, empty, antiquant_scale, empty,
                     per_token_scale, counts, empty, empty, empty, split_item, group_type, group_list_type, act_type,
                     tuning, quant_per_group_size, result, empty, empty);
    } else if (mx) {
        EXEC_NPU_CMD(aclnnGroupedMatmulV4, input, weights, biases, scale, empty, antiquant, empty,
                     per_token_scale, counts, empty, empty, empty, split_item, group_type, group_list_type, act_type,
                     result, empty, empty);
    } else {
        EXEC_NPU_CMD(aclnnGroupedMatmulV5, input, weights, biases, scale, empty, antiquant, empty,
                     per_token_scale, counts, empty, empty, empty, split_item, group_type, group_list_type, act_type,
                     tuning, result, empty, empty);
    }
}

}  // namespace ascend_moonep::ops
