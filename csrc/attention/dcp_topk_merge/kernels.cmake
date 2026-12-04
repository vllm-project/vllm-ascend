# SPDX-License-Identifier: Apache-2.0
set(dcp_topk_merge_src "${CMAKE_CURRENT_LIST_DIR}/dcp_w2_kernels.asc")
set(dcp_topk_merge_obj "${CMAKE_CURRENT_BINARY_DIR}/dcp_w2_kernels.o")

add_custom_command(
  OUTPUT "${dcp_topk_merge_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations -Wno-ignored-attributes
          "-I${CMAKE_CURRENT_LIST_DIR}"
          "-I${ASCEND_HOME_PATH}/include"
          "-I${ASCEND_HOME_PATH}/ascendc/include/basic_api/interface"
          "-I${ASCEND_HOME_PATH}/ascendc/include/basic_api/impl"
          -c "${dcp_topk_merge_src}" -o "${dcp_topk_merge_obj}"
  DEPENDS "${dcp_topk_merge_src}" "${CMAKE_CURRENT_LIST_DIR}/dcp_w2_kernels.h"
  VERBATIM)

target_sources(vllm_ascend_C PRIVATE "${dcp_topk_merge_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
