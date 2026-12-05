# SPDX-License-Identifier: Apache-2.0
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${ASCEND_HOME_PATH}/include")
set(CMAKE_REQUIRED_LIBRARIES ascendcl)
set(CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_HOME_PATH}/lib64")
check_cxx_source_compiles("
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
" HAVE_KIMI_DIRECT_UB_IPC)
cmake_pop_check_state()
if(NOT HAVE_KIMI_DIRECT_UB_IPC)
  return()
endif()

set(oproj_src "${CMAKE_CURRENT_LIST_DIR}/ub_reduce_scatter.asc")
set(oproj_obj "${CMAKE_CURRENT_BINARY_DIR}/oproj_ub_reduce_scatter.o")
add_custom_command(
  OUTPUT "${oproj_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${oproj_src}" -o "${oproj_obj}"
  DEPENDS "${oproj_src}" "${CMAKE_CURRENT_LIST_DIR}/ub_reduce_scatter.h"
  VERBATIM
)
add_library(vllm_ascend_kimi_mm_reducescatter SHARED "${oproj_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
separate_arguments(oproj_torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(vllm_ascend_kimi_mm_reducescatter PRIVATE ${oproj_torch_flags})
target_link_directories(vllm_ascend_kimi_mm_reducescatter PRIVATE "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(vllm_ascend_kimi_mm_reducescatter PRIVATE
  ${TORCH_LIBRARIES} torch_npu ascendc_runtime runtime profapi ascendcl acl_rt
  tiling_api platform register)
add_dependencies(vllm_ascend_C vllm_ascend_kimi_mm_reducescatter)
install(TARGETS vllm_ascend_kimi_mm_reducescatter DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
