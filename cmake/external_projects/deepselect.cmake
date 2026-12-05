# SPDX-License-Identifier: Apache-2.0
include(FetchContent)

FetchContent_Declare(deepselect
  GIT_REPOSITORY https://github.com/deepseek-ai/DeepSelect.git
  GIT_TAG bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18
  # CUTLASS is only needed by the CUDA build.
  GIT_SUBMODULES ""
  SOURCE_SUBDIR __vllm_fetch_only)
FetchContent_MakeAvailable(deepselect)

set(_ds_build "${CMAKE_CURRENT_BINARY_DIR}/deepselect_C")
set(_ds_builder "${CMAKE_CURRENT_LIST_DIR}/build_deepselect.py")
file(GLOB_RECURSE _ds_inputs CONFIGURE_DEPENDS
  "${deepselect_SOURCE_DIR}/csrc/*"
  "${deepselect_SOURCE_DIR}/deep_select/*.py"
  "${deepselect_SOURCE_DIR}/tests/kernelkit/*")

add_custom_command(
  OUTPUT "${_ds_build}/.built"
  COMMAND "${CMAKE_COMMAND}" -E env "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
          "${PYTHON_EXECUTABLE}" "${_ds_builder}" "${deepselect_SOURCE_DIR}" "${_ds_build}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${_ds_build}/.built"
  DEPENDS "${_ds_builder}" "${CMAKE_CURRENT_LIST_FILE}"
          "${CMAKE_CURRENT_LIST_DIR}/deepselect_host_compat.patch"
          "${deepselect_SOURCE_DIR}/setup.py" "${deepselect_SOURCE_DIR}/LICENSE" ${_ds_inputs}
  COMMENT "Building the DeepSelect Ascend wheel"
  VERBATIM)
add_custom_target(_deep_select_C DEPENDS "${_ds_build}/.built")
add_dependencies(vllm_ascend_C _deep_select_C)

install(DIRECTORY "${_ds_build}/deep_select/"
  DESTINATION "${VLLM_ASCEND_PACKAGE_DIR}/third_party/deep_select")
