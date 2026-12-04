# SPDX-License-Identifier: Apache-2.0
set(kda_concat_src "${CMAKE_CURRENT_LIST_DIR}/op_kernel/fast_concat_qkv_beta.asc")
set(kda_concat_obj "${CMAKE_CURRENT_BINARY_DIR}/fast_concat_qkv_beta.o")
add_custom_command(
  OUTPUT "${kda_concat_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}/op_kernel"
          -c "${kda_concat_src}" -o "${kda_concat_obj}"
  DEPENDS "${kda_concat_src}" "${CMAKE_CURRENT_LIST_DIR}/op_kernel/fast_concat_qkv_beta.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${kda_concat_obj}" "${CMAKE_CURRENT_LIST_DIR}/op_host/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
