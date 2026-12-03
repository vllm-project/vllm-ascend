# SPDX-License-Identifier: Apache-2.0
set(qli_sk_src "${CMAKE_CURRENT_LIST_DIR}/qli_sharedk_kernel.asc")
set(qli_sk_obj "${CMAKE_CURRENT_BINARY_DIR}/qli_sharedk_kernel.o")
file(GLOB qli_sk_headers CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/*.h"
  "${CMAKE_CURRENT_LIST_DIR}/vf/*.h")
add_custom_command(
  OUTPUT "${qli_sk_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O2 -fPIC
          -DENABLE_CV_COMM_VIA_SSBUF=true -Wno-deprecated-declarations
          "-I${CMAKE_CURRENT_LIST_DIR}" "-I${CMAKE_CURRENT_LIST_DIR}/vf"
          -c "${qli_sk_src}" -o "${qli_sk_obj}"
  DEPENDS "${qli_sk_src}" ${qli_sk_headers}
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${qli_sk_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
