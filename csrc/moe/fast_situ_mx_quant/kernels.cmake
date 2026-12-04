# SPDX-License-Identifier: Apache-2.0
set(fsitu_src "${CMAKE_CURRENT_LIST_DIR}/fast_situ_mx_quant.asc")
set(fsitu_obj "${CMAKE_CURRENT_BINARY_DIR}/fast_situ_mx_quant.o")
add_custom_command(
  OUTPUT "${fsitu_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations
          -c "${fsitu_src}" -o "${fsitu_obj}"
  DEPENDS "${fsitu_src}" "${CMAKE_CURRENT_LIST_DIR}/fast_situ_mx_quant.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${fsitu_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
