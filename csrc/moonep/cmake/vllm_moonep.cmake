# SPDX-License-Identifier: Apache-2.0

set(MOONEP_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(MOONEP_SHMEM_DIR "${MOONEP_ROOT}/../third_party/shmem/install/shmem")
if(NOT EXISTS "${MOONEP_SHMEM_DIR}/lib/libshmem.so")
  message(FATAL_ERROR "Build MoonEP SHMEM before configuring with csrc/moonep/build_shmem.sh ${SOC_VERSION}")
endif()

target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_ENABLE_MOONEP_OPS)
target_sources(vllm_ascend_C PRIVATE
  "${MOONEP_ROOT}/../moe/moonep_combine_publish/moonep_combine_publish_torch_adpt.cpp"
  "${MOONEP_ROOT}/../moe/moonep_combine_weighted/moonep_combine_udma_weighted.cpp"
  "${MOONEP_ROOT}/../moe/moonep_combine_weighted/moonep_combine_weighted_torch_adpt.cpp"
  "${MOONEP_ROOT}/../moe/moonep_dispatch/moonep_dispatch_torch_adpt.cpp"
  "${MOONEP_ROOT}/../moe/moonep_home_gmm/moonep_home_gmm_torch_adpt.cpp"
  "${MOONEP_ROOT}/../moe/moonep_home_gmm/moonep_gmm2_out.cpp"
  "${MOONEP_ROOT}/../moe/moonep_home_gmm/moonep_gmm2_tensor_list.cpp"
  "${MOONEP_ROOT}/../moe/moonep_planning/moonep_planning_torch_adpt.cpp"
  "${MOONEP_ROOT}/../moe/moonep_prefetch/moonep_prefetch_torch_adpt.cpp"
)
# torch_npu's op-plugin selects the named tensor API using CURRENT_VERSION.
set_property(SOURCE "${MOONEP_ROOT}/../moe/moonep_home_gmm/moonep_gmm2_tensor_list.cpp"
  APPEND PROPERTY COMPILE_DEFINITIONS "CURRENT_VERSION=V${Torch_VERSION_MAJOR}R${Torch_VERSION_MINOR}")

target_include_directories(vllm_ascend_C PRIVATE
  "${MOONEP_ROOT}" "${MOONEP_ROOT}/include" "${TORCH_NPU_PATH}/.."
  "${TORCH_NPU_PATH}/include/third_party/op-plugin")

pybind11_add_module(vllm_moonep_C NO_EXTRAS
  "${MOONEP_ROOT}/csrc/acl_shared_buffer.cpp"
  "${MOONEP_ROOT}/csrc/pybind.cpp"
)
add_dependencies(vllm_ascend_C vllm_moonep_C)
set_target_properties(vllm_moonep_C PROPERTIES OUTPUT_NAME _C INSTALL_RPATH "$ORIGIN/lib:$ORIGIN/../_cann_ops_custom/vendors/custom_transformer/op_api/lib")
target_compile_definitions(vllm_moonep_C PRIVATE TORCH_EXTENSION_NAME=_C)
target_include_directories(vllm_moonep_C PRIVATE
  "${MOONEP_ROOT}" "${MOONEP_ROOT}/include" "${MOONEP_ROOT}/csrc"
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
set(MOONEP_INSTALL_DIR "${VLLM_ASCEND_INSTALL_PATH}/moonep")
install(TARGETS vllm_moonep_C DESTINATION "${MOONEP_INSTALL_DIR}" COMPONENT moonep)
# Package only the SHMEM runtime and bootstrap plugins loaded by vllm_ascend.moonep.
install(FILES
  "${MOONEP_SHMEM_DIR}/lib/libshmem.so"
  "${MOONEP_SHMEM_DIR}/lib/libshmem_utils.so"
  "${MOONEP_SHMEM_DIR}/lib/aclshmem_bootstrap_config_store.so"
  DESTINATION "${MOONEP_INSTALL_DIR}/lib" COMPONENT moonep)
install(FILES "${MOONEP_SHMEM_DIR}/lib/aclshmem_bootstrap_uid.so"
  DESTINATION "${MOONEP_INSTALL_DIR}/lib" COMPONENT moonep OPTIONAL)
