# SPDX-License-Identifier: Apache-2.0
set(dcp_w4_src "${CMAKE_CURRENT_LIST_DIR}/dcp_w4_meta.asc")
set(dcp_w4_obj "${CMAKE_CURRENT_BINARY_DIR}/dcp_w4_meta.o")
add_custom_command(
  OUTPUT "${dcp_w4_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -D__ASC_FTZ__ -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dcp_w4_src}" -o "${dcp_w4_obj}"
  DEPENDS "${dcp_w4_src}" "${CMAKE_CURRENT_LIST_DIR}/dcp_w4_meta.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dcp_w4_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
