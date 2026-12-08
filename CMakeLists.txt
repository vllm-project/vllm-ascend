cmake_minimum_required(VERSION 3.16)
project(vllm_ascend_C)

set(CMAKE_CXX_STANDARD 17)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)

# Suppress potential warnings about unused manually-specified variables
set(ignoreMe "${VLLM_PYTHON_PATH}")

set(PYTHON_SUPPORTED_VERSIONS "3.9" "3.10" "3.11" "3.12")

find_package(pybind11 REQUIRED)

append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")
set(VLLM_ASCEND_INSTALL_PATH "${CMAKE_INSTALL_PREFIX}")

find_package(Torch REQUIRED)

run_python(TORCH_VERSION
  "import torch; print(torch.__version__)" "Failed to locate torch path")
set(TORCH_REQUIRED_VERSION "2.13.0")
if(NOT "${TORCH_VERSION}" VERSION_EQUAL "${TORCH_REQUIRED_VERSION}")
  message(FATAL_ERROR "Expected PyTorch version ${TORCH_REQUIRED_VERSION}, but found ${TORCH_VERSION}")
endif()

set(RUN_MODE "npu" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION ${SOC_VERSION})
message(STATUS "Detected SOC version: ${SOC_VERSION}")

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRINGS "Build type Release/Debug (default Release)" FORCE)
endif()

if (CMAKE_INSTALL_PREFIX STREQUAL /usr/local)
  set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/out" CACHE STRINGS "path to install()")
endif()

set(ASCEND_CANN_PACKAGE_PATH ${ASCEND_HOME_PATH})
if(EXISTS ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake)
else()
    message(FATAL_ERROR "ascendc_kernel_cmake does not exist, please check whether the cann package is installed.")
endif()

include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

file(GLOB KERNEL_FILES
${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/*.cpp)

set(VLLM_ASCEND_CUSTOM_OP
    ${KERNEL_FILES}
)

if(SOC_VERSION MATCHES "ascend950")
    message(STATUS "Hardware ${SOC_VERSION} detected: skip vllm_ascend_kernels compile")
else()
    ascendc_library(vllm_ascend_kernels SHARED
        ${VLLM_ASCEND_CUSTOM_OP}
    )
    # Let the LoRA kernels see the 310P platform so the bf16 branch is compiled
    # out consistently in both the host and device passes (310P has no bf16
    # vector support; the Python side already falls back to torch ops).
    # ascendc_library forwards compile definitions from the internal
    # "${target}_interface" target to its external device/host projects, so the
    # definition must be attached there instead of to the library target.
    if(SOC_VERSION MATCHES "ascend310p.*")
        target_compile_definitions(vllm_ascend_kernels_interface PRIVATE ASCEND_PLATFORM_310P)
        # The legacy host project does not receive DEFINITIONS from its parent;
        # it only reads HOST_COMPILE_OPTIONS from the interface target, so the
        # macro has to go through that channel for the host pass as well.
        set_target_properties(vllm_ascend_kernels_interface PROPERTIES
            HOST_COMPILE_OPTIONS "-DASCEND_PLATFORM_310P")
    endif()
endif()

message("TORCH_NPU_PATH is ${TORCH_NPU_PATH}")

if(SOC_VERSION MATCHES "ascend310p.*")
    file(GLOB VLLM_ASCEND_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/aclnn_torch_adapter/*.cpp)
else()
    file(GLOB VLLM_ASCEND_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/aclnn_torch_adapter/*.cpp)
endif()

# Sparse KV cache offloading is currently supported on Atlas A3 only.
if(SOC_VERSION MATCHES "ascend910_93.*")
  find_package(OpenMP REQUIRED)
endif()

include_directories(
  ${pybind11_INCLUDE_DIRS}
  ${PYTHON_INCLUDE_PATH}
  ${TORCH_INCLUDE_DIRS}
  # Prefer the selected CANN toolkit headers over the ACL snapshot bundled in
  # some torch_npu wheels. Feature checks below use ASCEND_HOME_PATH as well.
  ${ASCEND_HOME_PATH}/include
  ${TORCH_NPU_PATH}/include
)

set(
  INCLUDES
  ${TORCH_INCLUDE_DIRS}
  ${TORCH_NPU_INCLUDE_DIRS}
  ${ASCEND_HOME_PATH}/include
)

pybind11_add_module(vllm_ascend_C ${VLLM_ASCEND_SRC})
if(SOC_VERSION MATCHES "ascend910_93.*")
  target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_SPARSE_KV_OFFLOAD)
  target_link_libraries(vllm_ascend_C PRIVATE OpenMP::OpenMP_CXX)
endif()

# Detect aclrtMemcpyBatchAsync availability (CANN 8.5+)
# Can be overridden via VLLM_ASCEND_ENABLE_BATCH_MEMCPY env var (registered
# in vllm_ascend/envs.py, forwarded by setup.py as a CMake variable):
#   VLLM_ASCEND_ENABLE_BATCH_MEMCPY=1  -> force enable
#   VLLM_ASCEND_ENABLE_BATCH_MEMCPY=0  -> force disable
#   unset                               -> auto-detect from CANN headers
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES ${ASCEND_HOME_PATH}/include)
set(CMAKE_REQUIRED_LIBRARIES ascendcl)
set(CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_HOME_PATH}/lib64")

# Keep builds on older CANN versions working; endpoint selection must fail
# explicitly if the installed CANN lacks the user-to-physical conversion.
check_cxx_source_compiles("
  #include <acl/acl_rt.h>
  int main() {
    int32_t physical_id = 0;
    return aclrtGetPhyDevIdByUserDevId(0, &physical_id);
  }
" HAVE_ACLRT_GET_PHY_DEV_ID_BY_USER_DEV_ID)
if(HAVE_ACLRT_GET_PHY_DEV_ID_BY_USER_DEV_ID)
  target_compile_definitions(vllm_ascend_C PRIVATE CANN_DEVICE_ID_MAPPING)
endif()

if(DEFINED VLLM_ASCEND_ENABLE_BATCH_MEMCPY)
  if("${VLLM_ASCEND_ENABLE_BATCH_MEMCPY}" STREQUAL "1")
    message(STATUS "aclrtMemcpyBatchAsync: force enabled via VLLM_ASCEND_ENABLE_BATCH_MEMCPY=1")
    target_compile_definitions(vllm_ascend_C PRIVATE CANN_MEMCPY_BATCH_ASYNC)
  else()
    message(STATUS "aclrtMemcpyBatchAsync: force disabled via VLLM_ASCEND_ENABLE_BATCH_MEMCPY=0")
  endif()
else()
  # Test the full code pattern we actually use, including struct member access.
  # This ensures the macro is only defined when the API is fully compatible.
  check_cxx_source_compiles("
    #include <acl/acl_rt.h>
    int main() {
      aclrtMemLocation loc = {};
      loc.type = ACL_MEM_LOCATION_TYPE_HOST;
      loc.id = 0;
      aclrtMemcpyBatchAttr attr = {};
      attr.srcLoc = loc;
      attr.dstLoc = loc;
      (void)aclrtMemcpyBatchAsync;
      return 0;
    }
  " HAVE_ACLRT_MEMCPY_BATCH_ASYNC)
  if(HAVE_ACLRT_MEMCPY_BATCH_ASYNC)
    message(STATUS "aclrtMemcpyBatchAsync: detected in CANN headers, enabling batch memcpy path")
    target_compile_definitions(vllm_ascend_C PRIVATE CANN_MEMCPY_BATCH_ASYNC)
  else()
    message(STATUS "aclrtMemcpyBatchAsync: not found in CANN headers, using fallback aclrtMemcpyAsync loop")
  endif()
endif()

# ECCPUConnector stores encoder-cache data in a shared mmap. Newer CANN releases
# expose aclrtHostRegisterV2(..., ACL_HOST_REG_PINNED), which turns those mmap
# pages into real page-locked host memory. Keep the custom op available on older
# CANN releases as well, but make it fail with an actionable error at runtime
# instead of silently claiming that pageable memory is pinned.
check_cxx_source_compiles("
  #include <acl/acl_rt.h>
  int main() {
    void* ptr = nullptr;
    (void)aclrtHostRegisterV2(ptr, 0, ACL_HOST_REG_PINNED);
    (void)aclrtHostUnregister;
    return 0;
  }
" HAVE_ACLRT_HOST_REGISTER_V2_PINNED)
if(HAVE_ACLRT_HOST_REGISTER_V2_PINNED)
  message(STATUS "aclrtHostRegisterV2: pinned host registration available")
  target_compile_definitions(vllm_ascend_C PRIVATE CANN_HOST_REGISTER_V2_PINNED)
else()
  message(STATUS "aclrtHostRegisterV2: pinned host registration unavailable; ECCPUConnector will be rejected")
endif()

if(SOC_VERSION MATCHES "ascend310p.*")
    target_compile_definitions(vllm_ascend_C PRIVATE -DASCEND_PLATFORM_310P -DVLLM_ENABLE_LORA_DIRECT_KERNELS)
endif()

if(NOT (SOC_VERSION MATCHES "ascend310p.*|ascend950"))
    target_compile_definitions(vllm_ascend_C PRIVATE -DVLLM_ENABLE_ATB_AND_DIRECT_KERNELS)
endif()

target_link_directories(
  vllm_ascend_C
  PRIVATE
  ${TORCH_LIBRARY_DIRS}
  ${TORCH_NPU_PATH}/lib/
  ${ASCEND_HOME_PATH}/lib64
)

set(VLLM_ASCEND_C_COMMON_LIBS
  ${TORCH_LIBRARIES}
  torch_npu
  ascendcl
  tiling_api
  register
  platform
  ascendalog
  dl
  opapi
)

if(SOC_VERSION MATCHES "ascend950")
  target_link_libraries(
    vllm_ascend_C
    PUBLIC
    ${VLLM_ASCEND_C_COMMON_LIBS}
  )
else()
  target_link_libraries(
    vllm_ascend_C
    PUBLIC
    vllm_ascend_kernels
    ${VLLM_ASCEND_C_COMMON_LIBS}
  )
endif()

# The independent O projection operator needs the Ascend 950 Direct-UB IPC API.
if(SOC_VERSION MATCHES "ascend950" AND EXISTS "${ASCEND_HOME_PATH}/bin/bisheng")
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_INCLUDES "${ASCEND_HOME_PATH}/include")
  set(CMAKE_REQUIRED_LIBRARIES ascendcl)
  set(CMAKE_REQUIRED_LINK_OPTIONS "-L${ASCEND_HOME_PATH}/lib64")
  check_cxx_source_compiles("
    #include <acl/acl_rt.h>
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
  " HAVE_OPROJ_DIRECT_UB_IPC)
  unset(CMAKE_REQUIRED_INCLUDES)
  unset(CMAKE_REQUIRED_LIBRARIES)
  unset(CMAKE_REQUIRED_LINK_OPTIONS)
  if(HAVE_OPROJ_DIRECT_UB_IPC)
    include(csrc/ops/kimi_mm_reducescatter/kernels.cmake)
    set(CMAKE_REQUIRED_INCLUDES "${ASCEND_HOME_PATH}/include")
    check_cxx_source_compiles("
      #include <hccl/hccl_comm.h>
      int main() { return static_cast<int>(HCCL_OP_EXPANSION_MODE_CCU_SCHED_ONLY); }
    " HAVE_KIMI_HCCL_CCU_SCHED_ONLY)
    unset(CMAKE_REQUIRED_INCLUDES)
    if(HAVE_KIMI_HCCL_CCU_SCHED_ONLY)
      target_compile_definitions(vllm_ascend_kimi_mm_reducescatter PRIVATE HAVE_KIMI_HCCL_CCU_SCHED_ONLY)
    endif()
  endif()
endif()

target_link_options(vllm_ascend_C PRIVATE "-Wl,-rpath,$ORIGIN:$ORIGIN/lib:$ORIGIN/_cann_ops_custom/vendors/custom_transformer/op_api/lib")

# A3 shared host Engram uses the optional CANN Fabric-handle API.
if(SOC_VERSION MATCHES "ascend910_93.*")
  check_cxx_source_compiles("
    #include <acl/acl.h>
    int main() {
      aclrtMemFabricHandle handle{};
      (void)handle;
      (void)ACL_MEM_P2P_HUGE1G;
      (void)ACL_MEM_LOCATION_TYPE_HOST;
      (void)ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION;
      (void)aclrtMemExportToShareableHandleV2;
      (void)aclrtMemImportFromShareableHandleV2;
      return 0;
    }
  " HAVE_ENGRAM_HOST_VMM)
  if(HAVE_ENGRAM_HOST_VMM)
    find_package(Threads REQUIRED)
    add_library(engram_host_vmm SHARED csrc/engram_vmm/native.cpp)
    target_link_directories(engram_host_vmm PRIVATE ${ASCEND_HOME_PATH}/lib64)
    target_link_libraries(engram_host_vmm PRIVATE ascendcl Threads::Threads)
    add_dependencies(vllm_ascend_C engram_host_vmm)
    install(TARGETS engram_host_vmm DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
  endif()
endif()


if(EXISTS "${ASCEND_HOME_PATH}/include/hixl/hixl.h")
  find_library(ENGRAM_HIXL_LIBRARY cann_hixl PATHS ${ASCEND_HOME_PATH}/lib64)
  if(ENGRAM_HIXL_LIBRARY)
    add_library(engram_hixl SHARED csrc/engram_hixl/native.cpp)
    target_include_directories(engram_hixl PRIVATE ${ASCEND_HOME_PATH}/include)
    target_link_directories(engram_hixl PRIVATE ${ASCEND_HOME_PATH}/lib64)
    target_link_libraries(engram_hixl PRIVATE ${ENGRAM_HIXL_LIBRARY} ascendcl)
    add_dependencies(vllm_ascend_C engram_hixl)
    install(TARGETS engram_hixl DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
  endif()
endif()

if(SOC_VERSION MATCHES "ascend950")
  install(TARGETS vllm_ascend_C DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
else()
  install(TARGETS vllm_ascend_C vllm_ascend_kernels DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
endif()

if(SOC_VERSION MATCHES "ascend950")
  include(cmake/deepgemm/build.cmake)
endif()
