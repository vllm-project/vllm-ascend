# SPDX-License-Identifier: Apache-2.0
include(FetchContent)

if(DEFINED ENV{DEEP_SELECT_SRC_DIR})
  set(DEEP_SELECT_SRC_DIR "$ENV{DEEP_SELECT_SRC_DIR}")
endif()
if(DEEP_SELECT_SRC_DIR)
  get_filename_component(deep_select_SOURCE_DIR "${DEEP_SELECT_SRC_DIR}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
else()
  find_package(Git REQUIRED)
  set(_ds_revision e90f113014a2b8ad49082ecc4829c4511b1e9c13)
  # The Ascend build does not use the cutlass submodule, so it is not fetched.
  FetchContent_Declare(deep_select
    DOWNLOAD_COMMAND "${GIT_EXECUTABLE}" init <SOURCE_DIR>
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> fetch --depth=1 https://github.com/deepseek-ai/DeepSelect.git ${_ds_revision}
    COMMAND "${GIT_EXECUTABLE}" -C <SOURCE_DIR> checkout --detach ${_ds_revision}
    SOURCE_SUBDIR __vllm_fetch_only)
  FetchContent_MakeAvailable(deep_select)
endif()

set(_ds_build "${CMAKE_CURRENT_BINARY_DIR}/deep_select_C")
set(_ds_builder "${CMAKE_CURRENT_LIST_DIR}/../../tools/deep_select/build.py")
set(_ds_patch "${CMAKE_CURRENT_LIST_DIR}/../../tools/deep_select/ascend-toolchain-compatibility.patch")
file(GLOB_RECURSE _ds_inputs CONFIGURE_DEPENDS
  "${deep_select_SOURCE_DIR}/csrc/*" "${deep_select_SOURCE_DIR}/deep_select/*.py"
  "${deep_select_SOURCE_DIR}/tests/*")
add_custom_command(
  OUTPUT "${_ds_build}/.built"
  COMMAND "${PYTHON_EXECUTABLE}" "${_ds_builder}" "${deep_select_SOURCE_DIR}" "${_ds_build}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${_ds_build}/.built"
  DEPENDS "${_ds_builder}" "${_ds_patch}" "${CMAKE_CURRENT_LIST_FILE}"
    "${deep_select_SOURCE_DIR}/setup.py" ${_ds_inputs}
  COMMENT "Building DeepSelect with its native Ascend extension"
  VERBATIM)
add_custom_target(_deep_select_C DEPENDS "${_ds_build}/.built")
add_dependencies(vllm_ascend_C _deep_select_C)

if(NOT VLLM_ASCEND_PACKAGE_DIR)
  set(VLLM_ASCEND_PACKAGE_DIR "${VLLM_ASCEND_INSTALL_PATH}")
endif()
install(DIRECTORY "${_ds_build}/python/deep_select/" DESTINATION "${VLLM_ASCEND_PACKAGE_DIR}/third_party/deep_select")
