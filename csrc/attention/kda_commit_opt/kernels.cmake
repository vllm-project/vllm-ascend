# SPDX-License-Identifier: Apache-2.0
set(kda_cm_src "${CMAKE_CURRENT_LIST_DIR}/commit_kda_state.asc")
set(kda_cm_obj "${CMAKE_CURRENT_BINARY_DIR}/commit_kda_state.o")
add_custom_command(
  OUTPUT "${kda_cm_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${kda_cm_src}" -o "${kda_cm_obj}"
  DEPENDS "${kda_cm_src}" "${CMAKE_CURRENT_LIST_DIR}/commit_kda_state.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${kda_cm_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
