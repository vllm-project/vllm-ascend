# SPDX-License-Identifier: Apache-2.0
set(ops_root "${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc")
get_filename_component(ops "${ops_root}" REALPATH)
set(msa_dir "${ops}/msa_index_score/op_kernel")
set(gbsa_dir "${ops}/generic_block_sparse_attention/op_kernel")
set(mega "${ops}/mega_moe/op_kernel/arch22")
foreach(header IN ITEMS "${msa_dir}/arch22/msa_index_score_kernel_arch22.h"
                        "${gbsa_dir}/arch22/generic_block_sparse_attention_kernel_arch22_full_quant.h"
                        "${mega}/mega_moe_arch22.h" "${mega}/mega_moe_kernel_a3.hpp")
  if(NOT EXISTS "${header}")
    message(STATUS "Skipping MiniMax M3 A3 prefill: missing ${header}")
    return()
  endif()
endforeach()

message(STATUS "Building MiniMax M3 A3 prefill kernels")
set(stage "${CMAKE_CURRENT_BINARY_DIR}/headers")
set(prepare "${CMAKE_CURRENT_SOURCE_DIR}/specialize.py")
set(tik "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw")

# Regenerate the private copies when the SDK changes, including a switch
# to an installation with older file timestamps.
file(GLOB_RECURSE sdk_headers CONFIGURE_DEPENDS
     "${msa_dir}/*" "${gbsa_dir}/*" "${mega}/*" "${ops}/common/op_kernel/*" "${ops}/common/catlass/include/*")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/sdk-inputs" CONTENT "${sdk_headers}")
add_custom_command(
  OUTPUT "${stage}/ready" "${stage}/fc3/fc3.asc" "${stage}/fc8/fc3.asc"
  COMMAND "${CMAKE_COMMAND}" -E remove_directory "${stage}"
  COMMAND "${PYTHON_EXECUTABLE}" -B "${prepare}" "${ops}" "${stage}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${stage}/ready"
  DEPENDS specialize.py megamoe/specialize.py megamoe/fc3.asc msa/page16.inc
          "${CMAKE_CURRENT_BINARY_DIR}/sdk-inputs" ${sdk_headers}
  VERBATIM
)

# These entry points use Bisheng's mixed host/device mode and export a C ABI.
function(minimax_kernel name source)
  set(lib "${CMAKE_CURRENT_BINARY_DIR}/libminimax_m3_${name}.so")
  add_custom_command(
    OUTPUT "${lib}"
    COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -xasc --npu-arch=dav-2201 -std=c++17 -shared -fPIC
            ${ARGN} "-I${ASCEND_HOME_PATH}/include" "-I${tik}" "-I${tik}/interface"
            "-I${tik}/impl" "-I${tik}/lib" "${source}"
            "-L${ASCEND_HOME_PATH}/lib64" -lascendcl -lruntime -o "${lib}"
    DEPENDS "${stage}/ready" "${source}" CMakeLists.txt
    VERBATIM
  )
  set(kernels ${kernels} "${lib}" PARENT_SCOPE)
endfunction()

set(kernels)
set(msa "${CMAKE_CURRENT_SOURCE_DIR}/msa/index_score.asc")
set(gbsa "${CMAKE_CURRENT_SOURCE_DIR}/gbsa/attention.asc")
minimax_kernel(msa_c8 "${msa}" -O2 -DMSA_BF16=0 -I${stage}/c8 -I${ASCEND_HOME_PATH}/include/ascendc)
minimax_kernel(msa_bf16 "${msa}" -O2 -DMSA_BF16=1 -I${stage}/bf16 -I${ASCEND_HOME_PATH}/include/ascendc)
minimax_kernel(gbsa "${gbsa}" -O3 -I${stage}/gbsa -I${stage}/gbsa/op_kernel)
foreach(fc IN ITEMS fc3 fc8)
  minimax_kernel(${fc} "${stage}/${fc}/fc3.asc" -O3 -I${stage}/${fc} -I${mega} -I${mega}/utils
                 -I${ops}/common/op_kernel -I${ops}/common/catlass/include)
endforeach()

add_library(minimax_m3_submit SHARED queue/submit.cpp)
target_include_directories(minimax_m3_submit PRIVATE ${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc)
target_link_directories(minimax_m3_submit PRIVATE ${TORCH_LIBRARY_DIRS} ${TORCH_NPU_PATH}/lib)
target_link_libraries(minimax_m3_submit PRIVATE torch_npu torch_cpu c10)
add_custom_target(minimax_m3_a3_prefill DEPENDS ${kernels})
add_dependencies(minimax_m3_a3_prefill minimax_m3_submit)
add_dependencies(vllm_ascend_C minimax_m3_a3_prefill)
install(TARGETS minimax_m3_submit DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
install(FILES ${kernels} DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
