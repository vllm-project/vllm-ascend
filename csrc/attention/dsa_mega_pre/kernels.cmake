# SPDX-License-Identifier: Apache-2.0
set(dsa_mpre_src "${CMAKE_CURRENT_LIST_DIR}/mega_pre_dsa.asc")
set(dsa_mpre_obj "${CMAKE_CURRENT_BINARY_DIR}/mega_pre_dsa.o")
add_custom_command(
  OUTPUT "${dsa_mpre_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC -D__ASC_FTZ__
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${dsa_mpre_src}" -o "${dsa_mpre_obj}"
  DEPENDS "${dsa_mpre_src}" "${CMAKE_CURRENT_LIST_DIR}/mega_pre_dsa.h" "${CMAKE_CURRENT_LIST_DIR}/mega_pre_dsa_kernels.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${dsa_mpre_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
