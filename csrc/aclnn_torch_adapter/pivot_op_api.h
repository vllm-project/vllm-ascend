// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "op_api_common.h"

// Keep the workspace and input tensors alive until the queued PIVOT OpApi call completes.
#define EXEC_PIVOT_CMD(aclnn_api, ...)                                                                                \
  do {                                                                                                                \
    static const auto getWorkspaceSizeFuncAddr = GetOpApiFuncAddr(#aclnn_api "GetWorkspaceSize");                     \
    static const auto opApiFuncAddr = GetOpApiFuncAddr(#aclnn_api);                                                   \
    static const auto initMemAddr = GetOpApiFuncAddr("InitHugeMemThreadLocal");                                       \
    static const auto unInitMemAddr = GetOpApiFuncAddr("UnInitHugeMemThreadLocal");                                   \
    static const auto releaseMemAddr = GetOpApiFuncAddr("ReleaseHugeMem");                                            \
    TORCH_CHECK(getWorkspaceSizeFuncAddr != nullptr && opApiFuncAddr != nullptr, #aclnn_api, " or ",                  \
                #aclnn_api "GetWorkspaceSize", " not in ", GetOpApiLibName(), ", or ",                                \
                GetOpApiLibName(), "not found.");                                                                     \
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);                                                   \
    uint64_t workspace_size = 0;                                                                                      \
    uint64_t* workspace_size_addr = &workspace_size;                                                                  \
    aclOpExecutor* executor = nullptr;                                                                                \
    aclOpExecutor** executor_addr = &executor;                                                                        \
    InitHugeMemThreadLocal initMemFunc = reinterpret_cast<InitHugeMemThreadLocal>(initMemAddr);                       \
    UnInitHugeMemThreadLocal unInitMemFunc = reinterpret_cast<UnInitHugeMemThreadLocal>(unInitMemAddr);               \
    if (initMemFunc) {                                                                                                \
      initMemFunc(nullptr, false);                                                                                    \
    }                                                                                                                 \
    auto converted_params = ConvertTypes(__VA_ARGS__, workspace_size_addr, executor_addr);                            \
    static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(converted_params, getWorkspaceSizeFuncAddr);                \
    auto workspace_status = call(getWorkspaceSizeFunc, converted_params);                                             \
    TORCH_CHECK(workspace_status == 0, "call " #aclnn_api " failed, detail:", aclGetRecentErrMsg());                  \
    void* workspace_addr = nullptr;                                                                                   \
    at::Tensor workspace_tensor;                                                                                      \
    if (workspace_size != 0) {                                                                                        \
      at::TensorOptions options = at::TensorOptions(torch_npu::utils::get_npu_device_type());                         \
      workspace_tensor = at::empty({workspace_size}, options.dtype(at::kByte));                                       \
      workspace_addr = const_cast<void*>(workspace_tensor.storage().data());                                          \
    }                                                                                                                 \
    auto acl_call = [converted_params, workspace_addr, workspace_size, acl_stream, executor, workspace_tensor,        \
                     input_owners = std::make_tuple(__VA_ARGS__)]() -> int {                                          \
      typedef int (*OpApiFunc)(void*, uint64_t, aclOpExecutor*, const aclrtStream);                                   \
      OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr);                                               \
      auto api_ret = opApiFunc(workspace_addr, workspace_size, executor, acl_stream);                                 \
      TORCH_CHECK(api_ret == 0, "call " #aclnn_api " failed, detail:", aclGetRecentErrMsg());                         \
      ReleaseConvertTypes(converted_params);                                                                          \
      ReleaseHugeMem releaseMemFunc = reinterpret_cast<ReleaseHugeMem>(releaseMemAddr);                               \
      if (releaseMemFunc) {                                                                                           \
        releaseMemFunc(nullptr, false);                                                                               \
      }                                                                                                               \
      return api_ret;                                                                                                 \
    };                                                                                                                \
    /* Use the standard OpApi queue without adding device synchronization. */                                     \
    at_npu::native::OpCommand::RunOpApi(#aclnn_api, acl_call);                                                        \
    if (unInitMemFunc) {                                                                                              \
      unInitMemFunc(nullptr, false);                                                                                  \
    }                                                                                                                 \
  } while (false)
