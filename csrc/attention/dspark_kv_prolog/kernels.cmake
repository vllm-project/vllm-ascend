# SPDX-License-Identifier: Apache-2.0
set(dspark_kv_src "${CMAKE_CURRENT_LIST_DIR}/kv_write.asc")
set(dspark_kv_obj "${CMAKE_CURRENT_BINARY_DIR}/dspark_kv_write.o")
add_custom_command(
  OUTPUT "${dspark_kv_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dspark_kv_src}" -o "${dspark_kv_obj}"
  DEPENDS "${dspark_kv_src}" "${CMAKE_CURRENT_LIST_DIR}/kv_write.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dspark_kv_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
