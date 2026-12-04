# SPDX-License-Identifier: Apache-2.0
set(dspark_tl_src "${CMAKE_CURRENT_LIST_DIR}/fused_tail.asc")
set(dspark_tl_obj "${CMAKE_CURRENT_BINARY_DIR}/dspark_fused_tail.o")
add_custom_command(
  OUTPUT "${dspark_tl_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dspark_tl_src}" -o "${dspark_tl_obj}"
  DEPENDS "${dspark_tl_src}" "${CMAKE_CURRENT_LIST_DIR}/fused_tail.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dspark_tl_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
