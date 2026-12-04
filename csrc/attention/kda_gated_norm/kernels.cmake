# SPDX-License-Identifier: Apache-2.0
set(kda_gn_src "${CMAKE_CURRENT_LIST_DIR}/fused_transpose_gated_rmsnorm.asc")
set(kda_gn_obj "${CMAKE_CURRENT_BINARY_DIR}/fused_transpose_gated_rmsnorm.o")
add_custom_command(
  OUTPUT "${kda_gn_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${kda_gn_src}" -o "${kda_gn_obj}"
  DEPENDS "${kda_gn_src}" "${CMAKE_CURRENT_LIST_DIR}/fused_transpose_gated_rmsnorm.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${kda_gn_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
