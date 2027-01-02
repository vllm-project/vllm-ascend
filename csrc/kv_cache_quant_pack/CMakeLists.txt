# Load the device libraries only on first use of the A2 packer.
find_program(A2_MX_BISHENG bisheng HINTS "${ASCEND_HOME_PATH}/bin" "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin")
if(NOT A2_MX_BISHENG)
  message(WARNING "Skipping optional A2 MX KV kernels because bisheng was not found")
  return()
endif()

set(mx_flags)
foreach(base IN ITEMS "${ASCEND_HOME_PATH}" "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
  foreach(inc IN ITEMS include asc/include asc/include/adv_api tikcpp/tikcfw)
    if(IS_DIRECTORY "${base}/${inc}")
      list(APPEND mx_flags "-I${base}/${inc}")
    endif()
  endforeach()
  list(APPEND mx_flags "-L${base}/lib64")
endforeach()

foreach(layout IN ITEMS mxfp4_g16_bf16 mxfp8_g32_bf16 mxfp4_g32_e8m0)
  set(lib "${CMAKE_CURRENT_BINARY_DIR}/libkv_cache_${layout}.so")
  add_custom_command(
    OUTPUT "${lib}"
    COMMAND "${A2_MX_BISHENG}" -std=c++17 -O2 -shared -fPIC --npu-arch=dav-2201 ${mx_flags}
            "${CMAKE_CURRENT_SOURCE_DIR}/${layout}.asc" -lascendcl -lruntime -o "${lib}"
    DEPENDS "${layout}.asc" pages.h
    VERBATIM)
  list(APPEND mx_libs "${lib}")
endforeach()
add_custom_target(kv_cache_quant_kernels DEPENDS ${mx_libs})
install(FILES ${mx_libs} DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")

# Keep the A2 launchers out of the main extension's dependency tree.
add_library(kv_cache_quant_pack SHARED pack.cpp)
add_dependencies(kv_cache_quant_pack kv_cache_quant_kernels)
target_link_directories(kv_cache_quant_pack PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${TORCH_INSTALL_PREFIX}/lib" "${TORCH_NPU_PATH}/lib")
target_link_libraries(kv_cache_quant_pack PRIVATE torch_cpu c10 torch_npu ${mx_libs})
# The Ascend C toolchain can disable CMake-generated RPATHs. Match the main
# extension's explicit linker option so the loader finds the sibling kernels.
target_link_options(kv_cache_quant_pack PRIVATE "-Wl,-rpath,$ORIGIN")
add_dependencies(vllm_ascend_C kv_cache_quant_pack)
install(TARGETS kv_cache_quant_pack LIBRARY DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
