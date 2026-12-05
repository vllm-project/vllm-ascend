# SPDX-License-Identifier: Apache-2.0
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${ASCEND_HOME_PATH}/include")
set(CMAKE_REQUIRED_LIBRARIES ascendcl acl_rt hccl hcomm)
set(CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_HOME_PATH}/lib64")
check_cxx_source_compiles("
  #include <acl/acl.h>
  #include <hccl/hccl.h>
  #include <hccl/hccl_comm.h>
  int main() {
    HcclComm comm = nullptr;
    uint32_t rank = 0;
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI graph = nullptr;
    return HcclCommGetHandleWithName(nullptr, &comm)
        + HcclGetRankId(comm, &rank) + HcclGetRankSize(comm, &rank)
        + HcclAllGather(nullptr, nullptr, 1, HCCL_DATA_TYPE_INT32, comm, nullptr)
        + aclmdlRICaptureGetInfo(nullptr, &status, &graph);
  }
" HAVE_KIMI_HCCL_BOOTSTRAP_APIS)
if(NOT HAVE_KIMI_HCCL_BOOTSTRAP_APIS)
  cmake_pop_check_state()
  return()
endif()

target_sources(vllm_ascend_C PRIVATE "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_KIMI_HCCL_BOOTSTRAP)
target_link_libraries(vllm_ascend_C PRIVATE hccl hcomm acl_rt)

set(CMAKE_REQUIRED_LIBRARIES ascendcl acl_rt)
check_cxx_source_compiles("
  #include <acl/acl.h>
  #include <acl/acl_rt.h>
  #include <cstdint>
  int main() {
    char key[256] = {};
    int32_t pid = 0;
    void* imported = nullptr;
    return aclrtIpcMemGetExportKey(nullptr, 0, key, sizeof(key), ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION)
        + aclrtIpcMemSetAttr(key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK, 3)
        + aclrtDeviceGetBareTgid(&pid)
        + aclrtIpcMemSetImportPid(key, &pid, 1)
        + aclrtIpcMemImportByKey(&imported, key, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS)
        + aclrtIpcMemClose(key);
  }
" HAVE_KIMI_MM_REDUCESCATTER_APIS)
cmake_pop_check_state()
if(NOT HAVE_KIMI_MM_REDUCESCATTER_APIS OR NOT EXISTS "${ASCEND_HOME_PATH}/bin/bisheng")
  return()
endif()

set(kimi_kernel_src "${CMAKE_CURRENT_LIST_DIR}/kimi_mm_reducescatter.asc")
set(kimi_kernel_obj "${CMAKE_CURRENT_BINARY_DIR}/kimi_mm_reducescatter.o")
add_custom_command(
  OUTPUT "${kimi_kernel_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${kimi_kernel_src}" -o "${kimi_kernel_obj}"
  DEPENDS "${kimi_kernel_src}" "${CMAKE_CURRENT_LIST_DIR}/kimi_mm_reducescatter.h"
  VERBATIM
)

set_source_files_properties("${kimi_kernel_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
target_sources(vllm_ascend_C PRIVATE "${kimi_kernel_obj}")
target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER)
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
