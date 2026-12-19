# SPDX-License-Identifier: Apache-2.0

# The ACLNN project also scans attention/*, but this is a standalone Torch library.
if(NOT PROJECT_NAME STREQUAL "vllm_ascend_C" OR NOT TARGET vllm_ascend_C)
    return()
endif()
if(NOT RUN_MODE STREQUAL "npu" OR NOT SOC_VERSION MATCHES "^ascend910_93")
    return()
endif()

# Use the parent project's CANN headers and ascendcl link settings to probe
# the optional IPC API without running device code during configuration.
check_cxx_source_compiles([=[
    #include <acl/acl.h>
    int main() {
        void *local = nullptr, *peer = nullptr;
        char key[65]{};
        int32_t pid = 0;
        aclrtMalloc(&local, 4096, ACL_MEM_MALLOC_NORMAL_ONLY_P2P);
        aclrtDeviceGetBareTgid(&pid);
        aclrtIpcMemGetExportKey(local, 4096, key, sizeof(key), ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT);
        aclrtIpcMemSetImportPid(key, &pid, 1);
        aclrtIpcMemImportByKey(&peer, key, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
        aclrtIpcMemClose(key);
        return aclrtFree(local);
    }
]=] HAVE_O_PROJ_ACL_IPC)
if(NOT HAVE_O_PROJ_ACL_IPC)
    message(STATUS "Skipping o_proj_allreduce (CANN device IPC API unavailable)")
    return()
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
ascendc_library(o_proj_allreduce_kernel STATIC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/o_proj_allreduce.cpp)
if(TARGET o_proj_allreduce_kernel_interface)
    set_property(TARGET o_proj_allreduce_kernel_interface APPEND PROPERTY HOST_COMPILE_OPTIONS -fPIC)
endif()

add_library(vllm_ascend_o_proj_allreduce SHARED
    op_host/torch_binding.cpp
    op_host/ipc_context.cpp
    ${PROJECT_SOURCE_DIR}/csrc/kernels/compat/soc_guard.cpp)
target_include_directories(vllm_ascend_o_proj_allreduce BEFORE PRIVATE op_kernel)
target_link_directories(vllm_ascend_o_proj_allreduce PRIVATE
    ${TORCH_LIBRARY_DIRS} ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_options(vllm_ascend_o_proj_allreduce PRIVATE "LINKER:--wrap=aclrtGetSocName")
# Preserve registration-only objects emitted by the AscendC static library.
target_link_libraries(vllm_ascend_o_proj_allreduce PRIVATE
    "-Wl,--whole-archive" o_proj_allreduce_kernel "-Wl,--no-whole-archive"
    ${VLLM_ASCEND_C_COMMON_LIBS})

add_dependencies(vllm_ascend_C vllm_ascend_o_proj_allreduce)
install(TARGETS vllm_ascend_o_proj_allreduce DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
