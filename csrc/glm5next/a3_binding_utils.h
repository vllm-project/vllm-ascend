// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Shared TorchNPU storage, format, and embedded-blob helpers
// for GLM-5.3-Flash Ascend 910C custom kernels registered into _C_ascend.

#pragma once

#include <acl/acl_rt.h>
#include <ATen/ATen.h>
#include <torch_npu/csrc/core/NPUStorageImpl.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <cstring>
#include <typeinfo>

#ifndef VLLM_ASCEND_A3_SOC_VERSION
#error "VLLM_ASCEND_A3_SOC_VERSION must be defined by CMake"
#endif

#define GLM5NEXT_CAT4_IMPL(a, b, c, d) a##b##c##d
#define GLM5NEXT_CAT4(a, b, c, d) GLM5NEXT_CAT4_IMPL(a, b, c, d)
#define GLM5NEXT_KERNEL_BLOB_SYM(lib_name) GLM5NEXT_CAT4(__ascend_kernel_, VLLM_ASCEND_A3_SOC_VERSION, _, lib_name)

namespace vllm_ascend::glm5next {

struct AscendKernelsBlob {
    uint32_t version;
    uint32_t type_cnt;
    uint32_t aiv_type;
    uint32_t aiv_len;
    uint32_t aiv_file_len;
    uint8_t aiv_buf[1];
};

inline bool is_native_npu_storage(const at::Tensor& t)
{
    if (!t.defined() || !t.is_privateuseone() || !t.has_storage()) {
        return false;
    }
    auto* alloc = c10_npu::NPUCachingAllocator::get();
    if (alloc == nullptr || alloc->name() != "native") {
        return false;
    }
    const auto native_deleter = alloc->raw_deleter();
    if (native_deleter == nullptr) {
        return false;
    }
    const auto& storage = t.storage();
    if (storage.device_type() != c10::DeviceType::PrivateUse1) {
        return false;
    }
    auto* s_impl = storage.unsafeGetStorageImpl();
    if (s_impl == nullptr) {
        return false;
    }
    if (s_impl->allocator() != alloc || storage.data_ptr().get_deleter() != native_deleter) {
        return false;
    }
    const char* dyn_name = typeid(*s_impl).name();
    return dyn_name != nullptr && std::strcmp(dyn_name, "N9torch_npu14NPUStorageImplE") == 0;
}

inline bool is_nd_or_nchw_format(const at::Tensor& t)
{
    auto* impl = static_cast<torch_npu::NPUStorageImpl*>(t.storage().unsafeGetStorageImpl());
    if (impl == nullptr) {
        return false;
    }
    const auto fmt = impl->npu_desc_.npu_format_;
    return fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW;
}

inline bool is_native_nd_npu_tensor(const at::Tensor& t, const c10::Device& expected_dev)
{
    if (!is_native_npu_storage(t)) {
        return false;
    }
    if (t.device() != expected_dev) {
        return false;
    }
    if (t.numel() > 0 && t.data_ptr() == nullptr) {
        return false;
    }
    return is_nd_or_nchw_format(t);
}

inline void bump_version_if_needed(const at::Tensor& t)
{
    if (!t.is_inference()) {
        t.unsafeGetTensorImpl()->bump_version();
    }
}

inline bool is_ascend910_93_soc()
{
    const char* soc = aclrtGetSocName();
    return soc != nullptr && std::strncmp(soc, "Ascend910_93", 12) == 0;
}

inline bool ensure_acl_runtime_device_context(c10::DeviceIndex dev_idx)
{
    if (dev_idx < 0) {
        return false;
    }
    const int32_t target_dev = static_cast<int32_t>(dev_idx);
    aclrtContext cur_ctx = nullptr;
    int32_t cur_acl_dev = -1;
    const bool ready =
        (aclrtGetCurrentContext(&cur_ctx) == ACL_SUCCESS && cur_ctx != nullptr &&
         aclrtGetDevice(&cur_acl_dev) == ACL_SUCCESS && cur_acl_dev == target_dev);
    if (!ready) {
        (void)c10_npu::SetDevice(dev_idx);
        cur_ctx = nullptr;
        cur_acl_dev = -1;
        const bool after_tls =
            (aclrtGetCurrentContext(&cur_ctx) == ACL_SUCCESS && cur_ctx != nullptr &&
             aclrtGetDevice(&cur_acl_dev) == ACL_SUCCESS && cur_acl_dev == target_dev);
        if (!after_tls) {
            if (aclrtSetDevice(target_dev) != ACL_SUCCESS) {
                return false;
            }
            cur_ctx = nullptr;
            cur_acl_dev = -1;
            if (aclrtGetCurrentContext(&cur_ctx) != ACL_SUCCESS || cur_ctx == nullptr ||
                aclrtGetDevice(&cur_acl_dev) != ACL_SUCCESS || cur_acl_dev != target_dev) {
                return false;
            }
        }
    }
    return is_ascend910_93_soc();
}

inline bool is_stream_capturing_or_unknown(c10::DeviceIndex dev_idx)
{
    aclrtStream stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model_ri = nullptr;
    const aclError err = aclmdlRICaptureGetInfo(stream, &status, &model_ri);
    return err != ACL_SUCCESS || status != ACL_MODEL_RI_CAPTURE_STATUS_NONE;
}

inline void record_native_stream(const at::Tensor& t, c10_npu::NPUStream stream)
{
    c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
}

}  // namespace vllm_ascend::glm5next
