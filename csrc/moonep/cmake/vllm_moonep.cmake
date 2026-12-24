# SPDX-License-Identifier: Apache-2.0

set(MOONEP_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(MOONEP_SHMEM_DIR "${MOONEP_ROOT}/../third_party/shmem/install/shmem")
if(NOT EXISTS "${MOONEP_SHMEM_DIR}/lib/libshmem.so")
  message(FATAL_ERROR "Build MoonEP SHMEM before configuring with csrc/moonep/build_shmem.sh ${SOC_VERSION}")
endif()

pybind11_add_module(vllm_moonep_C NO_EXTRAS
  "${MOONEP_ROOT}/runtime/acl_shared_buffer.cpp"
  "${MOONEP_ROOT}/runtime/pybind.cpp"
)
add_dependencies(vllm_ascend_C vllm_moonep_C)
set_target_properties(vllm_moonep_C PROPERTIES OUTPUT_NAME _C INSTALL_RPATH "$ORIGIN/lib:$ORIGIN/../_cann_ops_custom/vendors/custom_transformer/op_api/lib")
target_compile_definitions(vllm_moonep_C PRIVATE TORCH_EXTENSION_NAME=_C)
target_include_directories(vllm_moonep_C PRIVATE
  "${MOONEP_ROOT}" "${MOONEP_ROOT}/include" "${MOONEP_ROOT}/runtime"
  "${MOONEP_SHMEM_DIR}/include" "${MOONEP_SHMEM_DIR}/src"
  "${TORCH_NPU_PATH}/.." "${ASCEND_HOME_PATH}/include"
  "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime"
  "${ASCEND_HOME_PATH}/x86_64-linux/pkg_inc/runtime"
)
target_link_directories(vllm_moonep_C PRIVATE
  ${TORCH_LIBRARY_DIRS} "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64")
get_filename_component(MOONEP_TORCH_LIBRARY_DIR "${TORCH_LIBRARY}" DIRECTORY)
find_library(MOONEP_TORCH_PYTHON torch_python HINTS "${MOONEP_TORCH_LIBRARY_DIR}" REQUIRED)

target_link_libraries(vllm_moonep_C PRIVATE
  ${TORCH_LIBRARIES} "${MOONEP_TORCH_PYTHON}" torch_npu ascendcl runtime opapi dl
  "${MOONEP_SHMEM_DIR}/lib/libshmem.so")
set(MOONEP_INSTALL_DIR "${VLLM_ASCEND_INSTALL_PATH}/distributed/moonep")
install(TARGETS vllm_moonep_C DESTINATION "${MOONEP_INSTALL_DIR}" COMPONENT moonep)
# SHMEM v1.8.0 uses the config store plugin for both UID and IP/port bootstrap.
install(FILES
  "${MOONEP_SHMEM_DIR}/lib/libshmem.so"
  "${MOONEP_SHMEM_DIR}/lib/libshmem_utils.so"
  "${MOONEP_SHMEM_DIR}/lib/aclshmem_bootstrap_config_store.so"
  DESTINATION "${MOONEP_INSTALL_DIR}/lib" COMPONENT moonep)
