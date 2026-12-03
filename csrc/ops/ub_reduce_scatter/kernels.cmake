# SPDX-License-Identifier: Apache-2.0
set(ubrs_src "${CMAKE_CURRENT_LIST_DIR}/ub_reduce_scatter.asc")
set(ubrs_obj "${CMAKE_CURRENT_BINARY_DIR}/ub_reduce_scatter.o")
add_custom_command(
  OUTPUT "${ubrs_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${ubrs_src}" -o "${ubrs_obj}"
  DEPENDS "${ubrs_src}" "${CMAKE_CURRENT_LIST_DIR}/ub_reduce_scatter.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${ubrs_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi ascendcl)
