# SPDX-License-Identifier: Apache-2.0
set(kda_pc_src "${CMAKE_CURRENT_LIST_DIR}/packed_conv1d.asc")
set(kda_pc_obj "${CMAKE_CURRENT_BINARY_DIR}/packed_conv1d.o")
if(SOC_VERSION MATCHES "ascend950")
  set(kda_pc_arch dav-3510)
else()
  set(kda_pc_arch dav-2201)
  set(kda_pc_defines -DKDA_PACKED_CONV_A3)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp"
    PROPERTIES COMPILE_DEFINITIONS KDA_PACKED_CONV_A3)
endif()
add_custom_command(
  OUTPUT "${kda_pc_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=${kda_pc_arch} -O3 -fPIC -D__ASC_FTZ__ ${kda_pc_defines}
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${kda_pc_src}" -o "${kda_pc_obj}"
  DEPENDS "${kda_pc_src}" "${CMAKE_CURRENT_LIST_DIR}/packed_conv1d.h"
  VERBATIM)
target_sources(vllm_ascend_C PRIVATE "${kda_pc_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
target_link_libraries(vllm_ascend_C PRIVATE ascendc_runtime runtime profapi)
