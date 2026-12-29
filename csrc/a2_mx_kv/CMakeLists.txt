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

foreach(kind IN ITEMS long swa index)
  set(lib "${CMAKE_CURRENT_BINARY_DIR}/liba2_mx_kv_${kind}.so")
  add_custom_command(
    OUTPUT "${lib}"
    COMMAND "${A2_MX_BISHENG}" -std=c++17 -O2 -shared -fPIC --npu-arch=dav-2201 ${mx_flags}
            "${CMAKE_CURRENT_SOURCE_DIR}/${kind}.asc" -lascendcl -lruntime -o "${lib}"
    DEPENDS "${kind}.asc" pages.h
    VERBATIM)
  list(APPEND mx_libs "${lib}")
endforeach()
add_custom_target(a2_mx_kv DEPENDS ${mx_libs})
install(FILES ${mx_libs} DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")

# Keep the A2 launchers out of the main extension's dependency tree.
add_library(a2_mx_kv_ops SHARED pack.cpp)
add_dependencies(a2_mx_kv_ops a2_mx_kv)
target_link_directories(a2_mx_kv_ops PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}" "${TORCH_INSTALL_PREFIX}/lib" "${TORCH_NPU_PATH}/lib")
target_link_libraries(a2_mx_kv_ops PRIVATE torch_cpu c10 torch_npu ${mx_libs})
# The Ascend C toolchain can disable CMake-generated RPATHs. Match the main
# extension's explicit linker option so the loader finds the sibling kernels.
target_link_options(a2_mx_kv_ops PRIVATE "-Wl,-rpath,$ORIGIN")
add_dependencies(vllm_ascend_C a2_mx_kv_ops)
install(TARGETS a2_mx_kv_ops LIBRARY DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
