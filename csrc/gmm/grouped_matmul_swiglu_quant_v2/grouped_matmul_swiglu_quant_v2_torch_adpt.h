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
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_V2_TORCH_ADPT_H
#define GROUPED_MATMUL_SWIGLU_QUANT_V2_TORCH_ADPT_H

#include <c10/util/ScopeExit.h>
#include <limits>

namespace vllm_ascend {
namespace {

constexpr int64_t kPackedWeightKTile = 16;
constexpr int64_t kPackedWeightNTile = 64;
constexpr int64_t kInt4PerByte = 2;
constexpr int64_t kInt4PerInt32 = 8;
constexpr int64_t kMaxW4A8Experts = 1024;
constexpr int64_t kMaxW4A8N = 10240;
constexpr int64_t kW4A8KLimit = 20000;

struct W4A8AclTensorList {
    const at::Tensor &tensor;
    c10::IntArrayRef storage_shape;
    aclDataType dtype;
    aclFormat format;
};

inline aclTensorList *ConvertType(const W4A8AclTensorList &input)
{
    static const auto create_tensor = GET_OP_API_FUNC(aclCreateTensor);
    static const auto create_list = GET_OP_API_FUNC(aclCreateTensorList);
    static const auto destroy_tensor = GET_OP_API_FUNC(aclDestroyTensor);
    TORCH_CHECK(create_tensor && create_list && destroy_tensor, "Missing ACL tensor descriptor APIs");
    const auto &tensor = input.tensor;
    auto *descriptor = create_tensor(tensor.sizes().data(), tensor.dim(), input.dtype,
        tensor.strides().data(), tensor.storage_offset(), input.format,
        input.storage_shape.data(), input.storage_shape.size(), const_cast<void *>(tensor.storage().data()));
    TORCH_CHECK(descriptor != nullptr, "Failed to create the W4A8 ACL tensor descriptor");
    const aclTensor *members[] = {descriptor};
    auto *descriptors = create_list(members, 1);
    if (descriptors == nullptr) {
        destroy_tensor(descriptor);
    }
    TORCH_CHECK(descriptors != nullptr, "Failed to create the W4A8 ACL tensor list");
    return descriptors;
}

inline void *GetOfficialW4A8GmmApi(const char *name)
{
    // The installed custom OPP exports the same symbol with an extra clamp argument.
    static const auto handle = []() -> void * {
        const char *home = std::getenv("ASCEND_HOME_PATH");
        if (home == nullptr) {
            return nullptr;
        }
        const auto path = real_path(std::string(home) + "/aarch64-linux/lib64/" + GetTransformerOpApiLibName());
        return path.empty() ? nullptr : dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    }();
    return handle == nullptr ? nullptr : dlsym(handle, name);
}

template <typename... Args>
void LaunchOfficialW4A8Gmm(std::array<c10::Storage, 8> buffers, Args &...args)
{
    static const auto workspace_api = GetOfficialW4A8GmmApi(
        "aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize");
    using RunApi = int (*)(void *, uint64_t, aclOpExecutor *, aclrtStream);
    static const auto run_api = reinterpret_cast<RunApi>(
        GetOfficialW4A8GmmApi("aclnnGroupedMatmulSwigluQuantWeightNzV2"));
    static const auto init = reinterpret_cast<InitHugeMemThreadLocal>(GetOpApiFuncAddr("InitHugeMemThreadLocal"));
    static const auto uninit = reinterpret_cast<UnInitHugeMemThreadLocal>(GetOpApiFuncAddr("UnInitHugeMemThreadLocal"));
    static const auto release = reinterpret_cast<ReleaseHugeMem>(GetOpApiFuncAddr("ReleaseHugeMem"));
    if (init) {
        init(nullptr, false);
    }
    auto reset_thread = c10::make_scope_exit([] {
        if (uninit) {
            uninit(nullptr, false);
        }
    });
    const auto release_memory = [] {
        if (release) {
            release(nullptr, false);
        }
    };
    auto release_before_submit = c10::make_scope_exit(release_memory);

    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    auto *workspace_size_ptr = &workspace_size;
    auto **executor_ptr = &executor;
    using Params = decltype(ConvertTypes(args..., workspace_size_ptr, executor_ptr));
    auto params = std::shared_ptr<Params>(new Params(ConvertTypes(args..., workspace_size_ptr, executor_ptr)),
        [](Params *owned) {
            ReleaseConvertTypes(*owned);
            delete owned;
        });
    static const auto get_workspace = ConvertToOpApiFunc(*params, workspace_api);
    const auto workspace_status = call(get_workspace, *params);
    TORCH_CHECK(workspace_status == 0, "Official W4A8 GMM workspace query failed: ", aclGetRecentErrMsg());

    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at::Tensor workspace;
    void *workspace_addr = nullptr;
    if (workspace_size != 0) {
        TORCH_CHECK(workspace_size <= std::numeric_limits<int64_t>::max(), "W4A8 GMM workspace is too large");
        workspace = at::empty({static_cast<int64_t>(workspace_size)},
            at::TensorOptions(torch_npu::utils::get_npu_device_type()).dtype(kByte));
        workspace_addr = workspace.data_ptr();
    }
    // Keep the workspace alive until submission. The caching allocator can then reuse
    // its storage for later commands on the same stream, in stream order.
    auto acl_call = [params = std::move(params), buffers = std::move(buffers), workspace_addr,
                     stream, executor, workspace_size, release_memory]() mutable -> int {
        auto cleanup = c10::make_scope_exit([&] {
            params.reset();
            release_memory();
        });
        const auto status = run_api(workspace_addr, workspace_size, executor, stream);
        TORCH_CHECK(status == 0, "Official W4A8 GMM launch failed: ", aclGetRecentErrMsg());
        return status;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("aclnnGroupedMatmulSwigluQuantWeightNzV2");
    cmd.SetCustomHandler(acl_call);
    release_before_submit.release();
    cmd.Run();
}

inline bool CanUseOfficialW4A8Gmm(
    const at::Tensor &x,
    const at::TensorList &weight,
    const at::TensorList &weight_scale,
    const at::Tensor &x_scale,
    const at::Tensor &group_list,
    const c10::optional<at::TensorList> &weight_assist_matrix)
{
    if (weight.size() != 1 || weight_scale.size() != 1 || !weight_assist_matrix || weight_assist_matrix->size() != 1) {
        return false;
    }
    const auto &w = weight[0];
    const auto &scale = weight_scale[0];
    const auto &assist = (*weight_assist_matrix)[0];
    if (x.dim() != 2 || x.scalar_type() != at::kChar || x.size(0) == 0 || !x.is_contiguous() ||
        w.dim() != 3 || w.scalar_type() != at::kInt || w.storage_offset() != 0 || !w.is_contiguous() ||
        scale.dim() != 2 || scale.scalar_type() != at::kLong || !scale.is_contiguous() ||
        assist.sizes() != scale.sizes() || assist.scalar_type() != at::kFloat || !assist.is_contiguous() ||
        x_scale.dim() != 1 || x_scale.size(0) != x.size(0) || x_scale.scalar_type() != at::kFloat || !x_scale.is_contiguous() ||
        group_list.dim() != 1 || group_list.scalar_type() != at::kLong || !group_list.is_contiguous() ||
        w.device() != x.device() || scale.device() != x.device() || assist.device() != x.device() ||
        x_scale.device() != x.device() || group_list.device() != x.device()) {
        return false;
    }
    const auto e = scale.size(0);
    const auto n = scale.size(1);
    const auto k = x.size(1);
    if (e == 0 || e > kMaxW4A8Experts || n == 0 || n > kMaxW4A8N || k == 0 || k >= kW4A8KLimit ||
        n % kPackedWeightNTile || k % kPackedWeightKTile ||
        group_list.size(0) != e || w.size(0) != e || w.size(1) != k || w.size(2) != n / kInt4PerInt32 ||
        w.storage().nbytes() != w.numel() * w.element_size() ||
        scale.storage_offset() != 0 || scale.storage().nbytes() != scale.numel() * scale.element_size() ||
        !x.is_privateuseone() || !IsOpInputBaseFormat(x) || !IsOpInputBaseFormat(assist) ||
        !IsOpInputBaseFormat(x_scale) || !IsOpInputBaseFormat(group_list) ||
        NPUBridge::GetNpuStorageImplDesc(scale).npu_format_ != ACL_FORMAT_ND) {
        return false;
    }
    const auto &storage = NPUBridge::GetNpuStorageImplDesc(w);
    // These weights were converted to NZ as packed bytes before the INT32 view.
    const std::array<int64_t, 5> byte_shape{
        e, n / kPackedWeightNTile, k / kPackedWeightKTile, kPackedWeightKTile, kPackedWeightNTile / kInt4PerByte};
    static const bool official_available =
        GetOfficialW4A8GmmApi("aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize") != nullptr &&
        GetOfficialW4A8GmmApi("aclnnGroupedMatmulSwigluQuantWeightNzV2") != nullptr;
    return official_available && storage.npu_format_ == ACL_FORMAT_FRACTAL_NZ &&
        c10::IntArrayRef(storage.storage_sizes_) == c10::IntArrayRef(byte_shape);
}

}  // namespace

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
    double swiglu_limit,
    bool use_official)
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
    if (use_official && swiglu_limit == 0.0 && !transpose_weight && dequant_mode_real == 0 &&
        dequant_dtype_real == 0 && quant_mode_real == 0 && (group_list_type == 0 || group_list_type == 1) &&
        !bias_real.defined() && !smooth_scale_real.defined() && tuning_config.empty() &&
        CanUseOfficialW4A8Gmm(x, weight, weight_scale, x_scale, group_list, weight_assist_matrix)) {
        const std::array<int64_t, 5> packed_shape{
            weight[0].size(0), n / kPackedWeightNTile, k / kPackedWeightKTile, kPackedWeightKTile, kPackedWeightNTile / kInt4PerInt32};
        const W4A8AclTensorList packed{weight[0], packed_shape, ACL_INT32, ACL_FORMAT_FRACTAL_NZ};
        const W4A8AclTensorList scales{weight_scale[0], weight_scale[0].sizes(), ACL_UINT64, ACL_FORMAT_ND};
        LaunchOfficialW4A8Gmm(
            {x.storage(), weight[0].storage(), weight_scale[0].storage(), x_scale.storage(), group_list.storage(),
                (*weight_assist_matrix)[0].storage(), output.storage(), output_scale.storage()},
            x, packed, scales, weight_assist_matrix, bias_real, x_scale, smooth_scale_real, group_list,
            dequant_mode_real, dequant_dtype_real, quant_mode_real, group_list_type, tuning_config, output, output_scale);
        return std::make_tuple(output, output_scale);
    }
    EXEC_NPU_CMD_WITH_RESOLVER(
        GetCustomOpApiFuncAddr, aclnnGroupedMatmulSwigluQuantWeightNzV2,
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
        swiglu_limit,
        output,
        output_scale);
    return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
}

}
#endif
