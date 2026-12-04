# SPDX-License-Identifier: Apache-2.0
set(lim_c8_src "${CMAKE_CURRENT_LIST_DIR}/lim_c8.asc")
set(lim_c8_obj "${CMAKE_CURRENT_BINARY_DIR}/lim_c8.o")
add_custom_command(
  OUTPUT "${lim_c8_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O2 -fPIC
          --cce-auto-sync=off -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${lim_c8_src}" -o "${lim_c8_obj}"
  DEPENDS "${lim_c8_src}" "${CMAKE_CURRENT_LIST_DIR}/lim_c8.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${lim_c8_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
