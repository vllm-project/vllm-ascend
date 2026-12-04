# SPDX-License-Identifier: Apache-2.0
set(kda_pc_src "${CMAKE_CURRENT_LIST_DIR}/packed_conv1d.asc")
set(kda_pc_obj "${CMAKE_CURRENT_BINARY_DIR}/packed_conv1d.o")
add_custom_command(
  OUTPUT "${kda_pc_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${kda_pc_src}" -o "${kda_pc_obj}"
  DEPENDS "${kda_pc_src}" "${CMAKE_CURRENT_LIST_DIR}/packed_conv1d.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${kda_pc_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
