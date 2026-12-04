# SPDX-License-Identifier: Apache-2.0
set(oproj_src "${CMAKE_CURRENT_LIST_DIR}/ub_reduce_scatter.asc")
set(oproj_obj "${CMAKE_CURRENT_BINARY_DIR}/oproj_ub_reduce_scatter.o")
add_custom_command(
  OUTPUT "${oproj_obj}"
  COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -O3 -fPIC
          -Wno-deprecated-declarations "-I${CMAKE_CURRENT_LIST_DIR}"
          -c "${oproj_src}" -o "${oproj_obj}"
  DEPENDS "${oproj_src}" "${CMAKE_CURRENT_LIST_DIR}/ub_reduce_scatter.h"
  VERBATIM
)
add_library(vllm_ascend_kimi_mm_reducescatter SHARED "${oproj_obj}" "${CMAKE_CURRENT_LIST_DIR}/torch_adapter.cpp")
separate_arguments(oproj_torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(vllm_ascend_kimi_mm_reducescatter PRIVATE ${oproj_torch_flags})
target_link_directories(vllm_ascend_kimi_mm_reducescatter PRIVATE "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(vllm_ascend_kimi_mm_reducescatter PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime runtime profapi ascendcl)
add_dependencies(vllm_ascend_C vllm_ascend_kimi_mm_reducescatter)
install(TARGETS vllm_ascend_kimi_mm_reducescatter DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
