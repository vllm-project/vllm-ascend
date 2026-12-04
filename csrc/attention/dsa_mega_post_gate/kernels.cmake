# SPDX-License-Identifier: Apache-2.0
set(dsa_mpg_src "${CMAKE_CURRENT_LIST_DIR}/op_kernel/mega_post_sfa_gate.asc")
set(dsa_mpg_obj "${CMAKE_CURRENT_BINARY_DIR}/mega_post_sfa_gate.o")
add_custom_command(
  OUTPUT "${dsa_mpg_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}/op_kernel"
          -c "${dsa_mpg_src}" -o "${dsa_mpg_obj}"
  DEPENDS "${dsa_mpg_src}" "${CMAKE_CURRENT_LIST_DIR}/op_kernel/mega_post_sfa_gate.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dsa_mpg_obj}" "${CMAKE_CURRENT_LIST_DIR}/op_host/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
