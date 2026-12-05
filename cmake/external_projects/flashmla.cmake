# SPDX-License-Identifier: Apache-2.0
include(FetchContent)

find_package(Git REQUIRED)
if(NOT FETCHCONTENT_SOURCE_DIR_FLASHMLA)
  set(_flashmla_revision bfba1fdfafc28fd9eb9b8e91319033976339940c)
  # The only submodule (cutlass) serves the CUDA kernels, so none is initialized.
  FetchContent_Declare(flashmla
    DOWNLOAD_COMMAND "${GIT_EXECUTABLE}" init <SOURCE_DIR>
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> fetch --depth=1 https://github.com/deepseek-ai/FlashMLA.git ${_flashmla_revision}
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> -c core.autocrlf=false checkout --detach ${_flashmla_revision}
    # The dependency's top-level CMakeLists is for IDE indexing.
    SOURCE_SUBDIR __vllm_fetch_only)
  FetchContent_MakeAvailable(flashmla)
else()
  set(flashmla_SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_FLASHMLA}")
endif()

# The pinned revision provides the five public TileLang leaves used by the FlashMLA cache adapters.
# Fetch only the Git tree. DeepInfer's runtime, weights and submodules are unnecessary.
if(FETCHCONTENT_SOURCE_DIR_DEEPINFER)
  set(deepinfer_SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_DEEPINFER}")
else()
  set(_deepinfer_revision d585e6542c0571176272d703f03c4807ae901284)
  FetchContent_Declare(deepinfer
    DOWNLOAD_COMMAND "${GIT_EXECUTABLE}" init <SOURCE_DIR>
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> fetch --depth=1 https://github.com/deepseek-ai/DeepInfer.git ${_deepinfer_revision}
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> -c core.autocrlf=false checkout --detach ${_deepinfer_revision}
    SOURCE_SUBDIR __vllm_fetch_only)
  FetchContent_MakeAvailable(deepinfer)
endif()
set(_tilelang_source "${deepinfer_SOURCE_DIR}/deepinfer/model_executor/layers/tilelang_ops")
if(NOT VLLM_ASCEND_PACKAGE_DIR)
  set(VLLM_ASCEND_PACKAGE_DIR "${VLLM_ASCEND_INSTALL_PATH}")
endif()
set(_tilelang_install "${VLLM_ASCEND_PACKAGE_DIR}/include/flashmla_kv")
install(FILES "${_tilelang_source}/common.py" "${_tilelang_source}/cache_common.py"
  "${deepinfer_SOURCE_DIR}/LICENSE" DESTINATION "${_tilelang_install}")
install(FILES "${_tilelang_source}/asc/kv_quant.py" "${_tilelang_source}/asc/store_kv_cache.py"
  "${_tilelang_source}/asc/load_paged_kv_cache.py" "${_tilelang_source}/asc/rstd_1ulp.py"
  "${_tilelang_source}/asc/fused_transform.py" DESTINATION "${_tilelang_install}/asc")
install(FILES "${flashmla_SOURCE_DIR}/LICENSE" DESTINATION "${_tilelang_install}" RENAME FLASHMLA-LICENSE)

set(_flashmla_build "${CMAKE_CURRENT_BINARY_DIR}/flashmla_C")
set(_flashmla_builder "${CMAKE_CURRENT_LIST_DIR}/flashmla_build.py")
# Dense kernels (csrc/cuda_kernels/sm*) are CUDA-only and not compiled, so only the headers they
# share with the Ascend build are tracked.
file(GLOB_RECURSE _flashmla_inputs CONFIGURE_DEPENDS
  "${flashmla_SOURCE_DIR}/csrc/api/*" "${flashmla_SOURCE_DIR}/csrc/ascend_kernels/*"
  "${flashmla_SOURCE_DIR}/csrc/3rdparty/kerutils/*"
  "${flashmla_SOURCE_DIR}/csrc/cuda_kernels/kv_cache_format.h" "${flashmla_SOURCE_DIR}/csrc/*.h")
add_custom_command(
  OUTPUT "${_flashmla_build}/_flashmla_C.so"
  COMMAND "${PYTHON_EXECUTABLE}" "${_flashmla_builder}" "${flashmla_SOURCE_DIR}" "${_flashmla_build}" "${CMAKE_CXX_COMPILER}"
  DEPENDS "${_flashmla_builder}" "${CMAKE_CURRENT_LIST_FILE}" ${_flashmla_inputs}
  COMMENT "Building the FlashMLA Ascend operators with bisheng"
  VERBATIM)
add_custom_target(_flashmla_C DEPENDS "${_flashmla_build}/_flashmla_C.so")
add_dependencies(vllm_ascend_C _flashmla_C)

# Stage the library next to the Python shim in the wheel package directory.
install(FILES "${_flashmla_build}/_flashmla_C.so" DESTINATION "${VLLM_ASCEND_PACKAGE_DIR}")
