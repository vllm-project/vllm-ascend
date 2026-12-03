# SPDX-License-Identifier: Apache-2.0
set(dcp_pc_src "${CMAKE_CURRENT_LIST_DIR}/dcp_pack_combine.asc")
set(dcp_pc_obj "${CMAKE_CURRENT_BINARY_DIR}/dcp_pack_combine.o")
add_custom_command(
  OUTPUT "${dcp_pc_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -D__ASC_FTZ__ -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dcp_pc_src}" -o "${dcp_pc_obj}"
  DEPENDS "${dcp_pc_src}" "${CMAKE_CURRENT_LIST_DIR}/dcp_pack_combine.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dcp_pc_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
