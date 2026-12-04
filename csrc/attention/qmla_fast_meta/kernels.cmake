# SPDX-License-Identifier: Apache-2.0
set(qmla_fm_src "${CMAKE_CURRENT_LIST_DIR}/fast_meta.asc")
set(qmla_fm_obj "${CMAKE_CURRENT_BINARY_DIR}/qmla_fast_meta.o")
add_custom_command(
  OUTPUT "${qmla_fm_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${qmla_fm_src}" -o "${qmla_fm_obj}"
  DEPENDS "${qmla_fm_src}" "${CMAKE_CURRENT_LIST_DIR}/fast_meta.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${qmla_fm_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
