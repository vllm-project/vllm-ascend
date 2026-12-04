# SPDX-License-Identifier: Apache-2.0
set(dspark_qp_src "${CMAKE_CURRENT_LIST_DIR}/qpack_write.asc")
set(dspark_qp_obj "${CMAKE_CURRENT_BINARY_DIR}/dspark_qpack_write.o")
add_custom_command(
  OUTPUT "${dspark_qp_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dspark_qp_src}" -o "${dspark_qp_obj}"
  DEPENDS "${dspark_qp_src}" "${CMAKE_CURRENT_LIST_DIR}/qpack_write.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dspark_qp_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
