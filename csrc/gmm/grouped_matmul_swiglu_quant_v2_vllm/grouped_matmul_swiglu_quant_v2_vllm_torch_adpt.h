/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_V2_VLLM_TORCH_ADPT_H
#define GROUPED_MATMUL_SWIGLU_QUANT_V2_VLLM_TORCH_ADPT_H

#include <array>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <tuple>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

struct SingleTensorAclList {
    const at::Tensor *tensor;
    aclDataType dtype;
    aclFormat format;
    std::array<int64_t, 5> storage_dims;
    uint64_t storage_ndims;
};

inline aclTensorList *ConvertType(const SingleTensorAclList &spec) {
    static const auto create_tensor = GET_OP_API_FUNC(aclCreateTensor);
    static const auto create_tensor_list = GET_OP_API_FUNC(aclCreateTensorList);
    if (!create_tensor || !create_tensor_list || !spec.tensor || !spec.tensor->defined()) {
        return nullptr;
    }
    const at::Tensor &tensor = *spec.tensor;
    const aclTensor *acl_tensor = create_tensor(
        tensor.sizes().data(), tensor.sizes().size(), spec.dtype, tensor.strides().data(),
        tensor.storage_offset(), spec.format, spec.storage_dims.data(), spec.storage_ndims,
        const_cast<void *>(tensor.storage().data()));
    if (!acl_tensor) {
        return nullptr;
    }
    aclTensorList *tensor_list = create_tensor_list(&acl_tensor, 1);
    if (!tensor_list) {
        ::Release(const_cast<aclTensor *>(acl_tensor));
    }
    return tensor_list;
}

inline bool is_cann_weight_nz_v2_available() {
    static const bool is_available = []() noexcept {
        void *ws = GetOpApiFuncAddr("aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize");
        void *ex = GetOpApiFuncAddr("aclnnGroupedMatmulSwigluQuantWeightNzV2");
        Dl_info wi{};
        Dl_info ei{};
        return ws && ex && dladdr(ws, &wi) && dladdr(ex, &ei) && wi.dli_fbase && wi.dli_fbase == ei.dli_fbase &&
               wi.dli_fname && !std::strstr(wi.dli_fname, "/custom_transformer/") &&
               !std::strstr(wi.dli_fname, "libcust_opapi.so");
    }();
    return is_available;
}

inline std::tuple<at::Tensor, at::Tensor> grouped_matmul_swiglu_quant_weight_nz_v2_cann(
    const at::Tensor &x, const at::TensorList &weight, const at::TensorList &weight_scale,
    const c10::optional<at::TensorList> weight_assist_matrix, const c10::optional<at::Tensor> &bias,
    const at::Tensor &x_scale, const c10::optional<at::Tensor> &smooth_scale, const at::Tensor &group_list,
    c10::optional<int64_t> dequant_mode, c10::optional<int64_t> dequant_dtype, c10::optional<int64_t> quant_mode,
    c10::optional<int64_t> quant_dtype, int64_t group_list_type, c10::optional<at::IntArrayRef> tuning_config) {
    (void)quant_dtype;
    const c10_npu::OptionalNPUGuard device_guard(x.device());
    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t e = weight[0].size(0);
    const int64_t n = weight_scale[0].sizes().back();
    at::Tensor output = at::empty({m, n / 2}, x.options().dtype(at::kChar));
    at::Tensor output_scale = at::empty({m}, x.options().dtype(at::kFloat));
    if (m == 0) {
        return std::make_tuple(output, output_scale);
    }
    const auto w_fmt = static_cast<int64_t>(NPUBridge::GetNpuStorageImplDesc(weight[0]).npu_format_);
    TORCH_CHECK(w_fmt == ACL_FORMAT_FRACTAL_NZ || w_fmt == 50, "weight[0] must use FRACTAL_NZ storage");
    SingleTensorAclList weight_spec{&weight[0], ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {e, n / 64, k / 16, 16, 8}, 5};
    SingleTensorAclList weight_scale_spec{
        &weight_scale[0], ACL_UINT64, ACL_FORMAT_ND,
        {static_cast<int64_t>(weight_scale[0].storage().nbytes() / weight_scale[0].itemsize())}, 1};
    int64_t dequant_mode_val = dequant_mode.value_or(0);
    int64_t dequant_dtype_val = dequant_dtype.value_or(0);
    int64_t quant_mode_val = quant_mode.value_or(0);
    auto assist_list = weight_assist_matrix;
    at::Tensor bias_tensor = bias.value_or(at::Tensor());
    at::Tensor smooth_scale_tensor = smooth_scale.value_or(at::Tensor());
    auto tuning = (tuning_config && !tuning_config->empty()) ? tuning_config : c10::nullopt;
    EXEC_NPU_CMD(aclnnGroupedMatmulSwigluQuantWeightNzV2, x, weight_spec, weight_scale_spec, assist_list,
                 bias_tensor, x_scale, smooth_scale_tensor, group_list, dequant_mode_val, dequant_dtype_val,
                 quant_mode_val, group_list_type, tuning, output, output_scale);
    return std::make_tuple(output, output_scale);
}

std::tuple<at::Tensor, at::Tensor> grouped_matmul_swiglu_quant_v2(
    const at::Tensor & x,
    const at::TensorList &weight,
    const at::TensorList &weight_scale,
    const at::Tensor & x_scale,
    const at::Tensor & group_list,
    const c10::optional<at::Tensor> & smooth_scale,
    const c10::optional<at::TensorList> weight_assist_matrix,
    const c10::optional<at::Tensor> & bias,
    c10::optional<int64_t> dequant_mode,
    c10::optional<int64_t> dequant_dtype,
    c10::optional<int64_t> quant_mode,
    c10::optional<int64_t> quant_dtype,
    bool transpose_weight,
    int64_t group_list_type,
    at::IntArrayRef tuning_config,
    double swiglu_limit)
{

    auto x_size = x.sizes();
    int n = weight_scale[0].sizes().back();
    int m = x_size[0];
    int k = x_size[1];

    at::Tensor output =  at::empty({m, n/2}, x.options().dtype(at::kChar));
    at::Tensor output_scale =  at::empty({m}, x.options().dtype(at::kFloat));
    int64_t dequant_mode_real = dequant_mode.value_or(0);
    int64_t dequant_dtype_real = dequant_dtype.value_or(0);
    int64_t quant_mode_real = quant_mode.value_or(0);
    auto bias_real = bias.value_or(at::Tensor());
    auto smooth_scale_real = smooth_scale.value_or(at::Tensor());
    double swiglu_limit_f = static_cast<double>(swiglu_limit);
    auto ws=weight[0].sizes();
    // Use the Vllm-suffixed 18-parameter ABI (with swiglu_limit) so it coexists
    // cleanly with CANN's official 17-parameter aclnnGroupedMatmulSwigluQuantWeightNzV2.
    EXEC_NPU_CMD(
        aclnnGroupedMatmulSwigluQuantWeightNzV2Vllm,
        x,
        weight,
        weight_scale,
        weight_assist_matrix,
        bias_real,
        x_scale,
        smooth_scale_real,
        group_list,
        dequant_mode_real,
        dequant_dtype_real,
        quant_mode_real,
        group_list_type,
        tuning_config,
        swiglu_limit_f,
        output,
        output_scale);
    return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
}

}
#endif
