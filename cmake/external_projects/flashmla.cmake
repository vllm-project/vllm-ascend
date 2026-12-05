# SPDX-License-Identifier: Apache-2.0
include(FetchContent)

if(DEFINED ENV{FLASH_MLA_SRC_DIR})
  set(FLASH_MLA_SRC_DIR "$ENV{FLASH_MLA_SRC_DIR}")
endif()
if(FLASH_MLA_SRC_DIR)
  get_filename_component(flashmla_SOURCE_DIR "${FLASH_MLA_SRC_DIR}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
else()
  find_package(Git REQUIRED)
  set(_flashmla_revision bfba1fdfafc28fd9eb9b8e91319033976339940c)
  # The only submodule (cutlass) serves the CUDA kernels, so none is initialized.
  FetchContent_Declare(flashmla
    DOWNLOAD_COMMAND "${GIT_EXECUTABLE}" init <SOURCE_DIR>
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> fetch --depth=1 https://github.com/deepseek-ai/FlashMLA.git ${_flashmla_revision}
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> checkout --detach ${_flashmla_revision}
    # The dependency's top-level CMakeLists is for IDE indexing.
    SOURCE_SUBDIR __vllm_fetch_only)
  FetchContent_MakeAvailable(flashmla)
endif()

set(_flashmla_build "${CMAKE_CURRENT_BINARY_DIR}/flashmla_C")
set(_flashmla_builder "${CMAKE_CURRENT_LIST_DIR}/../../tools/flashmla/build.py")
# Dense kernels (csrc/cuda_kernels/sm*) are CUDA-only and not compiled, so only the headers they
# share with the Ascend build are tracked.
file(GLOB_RECURSE _flashmla_inputs CONFIGURE_DEPENDS
  "${flashmla_SOURCE_DIR}/csrc/api/*" "${flashmla_SOURCE_DIR}/csrc/ascend_kernels/*"
  "${flashmla_SOURCE_DIR}/csrc/3rdparty/kerutils/*"
  "${flashmla_SOURCE_DIR}/csrc/cuda_kernels/kv_cache_format.h" "${flashmla_SOURCE_DIR}/csrc/*.h")
add_custom_command(
  OUTPUT "${_flashmla_build}/.built"
  COMMAND "${PYTHON_EXECUTABLE}" "${_flashmla_builder}" "${flashmla_SOURCE_DIR}" "${_flashmla_build}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${_flashmla_build}/.built"
  DEPENDS "${_flashmla_builder}" "${CMAKE_CURRENT_LIST_FILE}" ${_flashmla_inputs}
  COMMENT "Building the FlashMLA Ascend operators with bisheng"
  VERBATIM)
add_custom_target(_flashmla_C DEPENDS "${_flashmla_build}/.built")
add_dependencies(vllm_ascend_C _flashmla_C)

# Same destination as vllm_ascend_C: CMAKE_INSTALL_PREFIX is the source package for editable
# builds and build_lib for wheels, so the library lands next to its Python shim in both cases.
install(FILES "${_flashmla_build}/_flashmla_C.so" DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
