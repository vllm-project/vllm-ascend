# SPDX-License-Identifier: Apache-2.0
set(hisparse_copy_sfa_src "${CMAKE_CURRENT_LIST_DIR}/fused_copy_sfa_c8.asc")
set(hisparse_copy_sfa_obj "${CMAKE_CURRENT_BINARY_DIR}/fused_copy_sfa_c8.o")

add_custom_command(
  OUTPUT "${hisparse_copy_sfa_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          --cce-auto-sync=off
          -mllvm -cce-vf-remove-membar=false
          -mllvm -cce-aicore-hoist-movemask=false
          -Wno-deprecated-declarations -Wno-ignored-attributes
          "-I${CMAKE_CURRENT_LIST_DIR}"
          "-I${ASCEND_HOME_PATH}/include"
          "-I${ASCEND_HOME_PATH}/ascendc/include/basic_api/interface"
          "-I${ASCEND_HOME_PATH}/ascendc/include/basic_api/impl"
          -c "${hisparse_copy_sfa_src}" -o "${hisparse_copy_sfa_obj}"
  DEPENDS "${hisparse_copy_sfa_src}" "${CMAKE_CURRENT_LIST_DIR}/fused_copy_sfa_c8.h"
  VERBATIM)

target_sources(vllm_ascend_C PRIVATE "${hisparse_copy_sfa_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
