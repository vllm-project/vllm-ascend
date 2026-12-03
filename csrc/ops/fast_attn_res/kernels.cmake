# SPDX-License-Identifier: Apache-2.0
set(far_src "${CMAKE_CURRENT_LIST_DIR}/fast_attn_res_fwd.asc")
set(far_obj "${CMAKE_CURRENT_BINARY_DIR}/fast_attn_res_fwd.o")
add_custom_command(
  OUTPUT "${far_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${far_src}" -o "${far_obj}"
  DEPENDS "${far_src}" "${CMAKE_CURRENT_LIST_DIR}/fast_attn_res.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${far_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
