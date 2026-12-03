# SPDX-License-Identifier: Apache-2.0
set(dcp_dgd_src "${CMAKE_CURRENT_LIST_DIR}/dcp_sharedkv_dgd.asc")
set(dcp_dgd_obj "${CMAKE_CURRENT_BINARY_DIR}/dcp_sharedkv_dgd.o")
set(dcp_mla_src "${CMAKE_CURRENT_LIST_DIR}/dcp_sharedkv_masked_mla_lse.asc")
set(dcp_mla_obj "${CMAKE_CURRENT_BINARY_DIR}/dcp_sharedkv_masked_mla_lse.o")

add_custom_command(
  OUTPUT "${dcp_dgd_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations -Wno-ignored-attributes "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dcp_dgd_src}" -o "${dcp_dgd_obj}"
  DEPENDS "${dcp_dgd_src}" "${CMAKE_CURRENT_LIST_DIR}/dcp_sharedkv_mla.h"
  VERBATIM)

add_custom_command(
  OUTPUT "${dcp_mla_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          --cce-auto-sync=off
          -mllvm -cce-vf-remove-membar=false
          -mllvm -cce-aicore-hoist-movemask=false
          -Wno-deprecated-declarations -Wno-ignored-attributes "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dcp_mla_src}" -o "${dcp_mla_obj}"
  DEPENDS "${dcp_mla_src}" "${CMAKE_CURRENT_LIST_DIR}/dcp_sharedkv_mla.h"
  VERBATIM)

target_sources(vllm_ascend_C PRIVATE "${dcp_dgd_obj}" "${dcp_mla_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
