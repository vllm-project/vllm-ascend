// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "op_api_common.h"

namespace vllm_ascend::hisparse {
inline void UseStreamResource(aclrtStream stream)
{
    using Function = aclError (*)(aclrtStream);
    static auto handle = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    static auto use_stream = handle
        ? reinterpret_cast<Function>(dlsym(handle, "aclrtUseStreamResInCurrentThread")) : nullptr;
    TORCH_CHECK(use_stream != nullptr, "aclrtUseStreamResInCurrentThread is unavailable");
    TORCH_CHECK(use_stream(stream) == ACL_SUCCESS, "aclrtUseStreamResInCurrentThread failed");
}

// Use the same ordered enqueue path as the Copy-SFA launcher. The workspace
// and all views backing the ACL descriptors must outlive the queued callback.
// One immutable instance per ACLNN entry point, resolved on first use.
class OrderedOp {
    using Launch = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
    const std::string name;
    void* const workspace;
    const Launch launch;
    const InitHugeMemThreadLocal init;
    const UnInitHugeMemThreadLocal uninit;
    const ReleaseHugeMem release;

public:
    explicit OrderedOp(const char* api)
        : name(api), workspace(GetOpApiFuncAddr((name + "GetWorkspaceSize").c_str())),
          launch(reinterpret_cast<Launch>(GetOpApiFuncAddr(api))),
          init(reinterpret_cast<InitHugeMemThreadLocal>(GetOpApiFuncAddr("InitHugeMemThreadLocal"))),
          uninit(reinterpret_cast<UnInitHugeMemThreadLocal>(GetOpApiFuncAddr("UnInitHugeMemThreadLocal"))),
          release(reinterpret_cast<ReleaseHugeMem>(GetOpApiFuncAddr("ReleaseHugeMem"))) {
        TORCH_CHECK(workspace && launch, "Missing HiSparse ACLNN entry point for ", name);
    }

    template <typename KeepAlive, typename... Args>
    void operator()(const KeepAlive& keepalive, Args&... args) const {
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        if (c10_npu::check_enqueue_need_use(stream)) UseStreamResource(stream);
        uint64_t size = 0;
        aclOpExecutor* executor = nullptr;
        auto sizePtr = &size;
        auto executorPtr = &executor;
        if (init) init(nullptr, false);
        auto converted = ConvertTypes(args..., sizePtr, executorPtr);
        const auto status = call(ConvertToOpApiFunc(converted, workspace), converted);
        if (status != 0) {
            ReleaseConvertTypes(converted);
            if (release) release(nullptr, false);
            if (uninit) uninit(nullptr, false);
            TORCH_CHECK(false, name, "GetWorkspaceSize failed: ", status, " ", aclGetRecentErrMsg());
        }
        at::Tensor buffer;
        if (size) {
            auto options = at::TensorOptions(torch_npu::utils::get_npu_device_type()).dtype(at::kByte);
            buffer = at::empty({static_cast<int64_t>(size)}, options);
        }
        auto run = [this, keepalive, converted, stream, buffer, size, executor]() -> int {
            (void)keepalive;
            if (c10_npu::check_dequeue_need_use(stream)) UseStreamResource(stream);
            const auto result = launch(size ? buffer.data_ptr() : nullptr, size, executor, stream);
            ReleaseConvertTypes(converted);
            if (release) release(nullptr, false);
            TORCH_CHECK(result == 0, name, " failed: ", result, " ", aclGetRecentErrMsg());
            return result;
        };
        at_npu::native::OpCommand::RunOpApiV2(name, run);
        if (uninit) uninit(nullptr, false);
    }
};
}  // namespace vllm_ascend::hisparse
