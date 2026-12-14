// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <dlfcn.h>
#include <torch_npu/csrc/core/npu/interface/HcclInterface.h>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend::kimi_mmrs {

// Resolve optional SDK entry points at worker startup. Keep their libraries
// loaded for the lifetime of the exported peer buffers.
template <typename Symbol>
inline Symbol loadRuntimeSymbol(void* library, const char* name, void* alternate = nullptr)
{
    void* symbol = library != nullptr ? dlsym(library, name) : nullptr;
    if (symbol == nullptr && alternate != nullptr) {
        symbol = dlsym(alternate, name);
    }
    return reinterpret_cast<Symbol>(symbol != nullptr ? symbol : dlsym(RTLD_DEFAULT, name));
}

struct RuntimeApi {
    RuntimeApi()
    {
        auto* hccl = dlopen("libhccl.so", RTLD_LAZY | RTLD_LOCAL);
        auto* hcomm = dlopen("libhcomm.so", RTLD_LAZY | RTLD_LOCAL);
        auto* acl = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL);
        auto* runtime = dlopen("libacl_rt.so", RTLD_LAZY | RTLD_LOCAL);
        getComm = loadRuntimeSymbol<decltype(getComm)>(hccl, "HcclCommGetHandleWithName", hcomm);
        getRank = loadRuntimeSymbol<decltype(getRank)>(hccl, "HcclGetRankId", hcomm);
        getRankCount = loadRuntimeSymbol<decltype(getRankCount)>(hccl, "HcclGetRankSize", hcomm);
        allGather = loadRuntimeSymbol<decltype(allGather)>(hccl, "HcclAllGather", hcomm);
        getCaptureInfo = loadRuntimeSymbol<decltype(getCaptureInfo)>(acl, "aclmdlRICaptureGetInfo", runtime);
        getDeviceInfo = loadRuntimeSymbol<decltype(getDeviceInfo)>(acl, "aclrtGetDeviceInfo", runtime);
        getExportKey = loadRuntimeSymbol<decltype(getExportKey)>(acl, "aclrtIpcMemGetExportKey", runtime);
        setAttribute = loadRuntimeSymbol<decltype(setAttribute)>(acl, "aclrtIpcMemSetAttr", runtime);
        getBareTgid = loadRuntimeSymbol<decltype(getBareTgid)>(acl, "aclrtDeviceGetBareTgid", runtime);
        setImportPid = loadRuntimeSymbol<decltype(setImportPid)>(acl, "aclrtIpcMemSetImportPid", runtime);
        importByKey = loadRuntimeSymbol<decltype(importByKey)>(acl, "aclrtIpcMemImportByKey", runtime);
        closeImport = loadRuntimeSymbol<decltype(closeImport)>(acl, "aclrtIpcMemClose", runtime);
        aclnnReady = GetOpApiFuncAddr("aclnnKimiMmReducescatterGetWorkspaceSize") != nullptr &&
            GetOpApiFuncAddr("aclnnKimiMmReducescatter") != nullptr;
    }

    bool canBootstrap() const
    {
        return getComm && getRank && getRankCount && allGather && getCaptureInfo;
    }

    bool canProject() const
    {
        return aclnnReady && getDeviceInfo && getExportKey && setAttribute && getBareTgid &&
            setImportPid && importByKey && closeImport;
    }

    // Use the HCCL types already included by torch_npu. Toolkit hccl_comm.h
    // can define incompatible configuration structs in the same translation unit.
    HcclResult (*getComm)(const char*, HcclComm*);
    HcclResult (*getRank)(HcclComm, uint32_t*);
    HcclResult (*getRankCount)(HcclComm, uint32_t*);
    HcclResult (*allGather)(void*, void*, uint64_t, HcclDataType, HcclComm, aclrtStream);
    decltype(&::aclmdlRICaptureGetInfo) getCaptureInfo;
    decltype(&::aclrtGetDeviceInfo) getDeviceInfo;
    decltype(&::aclrtIpcMemGetExportKey) getExportKey;
    decltype(&::aclrtIpcMemSetAttr) setAttribute;
    decltype(&::aclrtDeviceGetBareTgid) getBareTgid;
    decltype(&::aclrtIpcMemSetImportPid) setImportPid;
    decltype(&::aclrtIpcMemImportByKey) importByKey;
    decltype(&::aclrtIpcMemClose) closeImport;
    bool aclnnReady;
};

inline const RuntimeApi& runtimeApi()
{
    static const RuntimeApi api;
    return api;
}

}  // namespace vllm_ascend::kimi_mmrs
