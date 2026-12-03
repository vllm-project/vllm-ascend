# SPDX-License-Identifier: Apache-2.0
set(cc1d_src "${CMAKE_CURRENT_LIST_DIR}/causal_conv1d_opt.asc")
set(cc1d_obj "${CMAKE_CURRENT_BINARY_DIR}/causal_conv1d_opt.o")
add_custom_command(
  OUTPUT "${cc1d_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -D__ASC_FTZ__ -Wno-deprecated-declarations
          -c "${cc1d_src}" -o "${cc1d_obj}"
  DEPENDS "${cc1d_src}" "${CMAKE_CURRENT_LIST_DIR}/causal_conv1d_opt.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${cc1d_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
