# SPDX-License-Identifier: Apache-2.0
# Embed the CCE objects so editable installs and wheels need only one shared library.
set(huginn_images)
file(GLOB huginn_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.h")
foreach(kernel vector gate_up qkv qkv_nz loopmax_qkv gate_up_nz loopmax_gate_up adapter_half_fp32 mlp_down_nz loopmax_mlp_down attn_out loopmax_attn_out loopmax_adapter loopmax_vocab)
  set(arch dav-c220-cube)
  if(kernel STREQUAL "vector")
    set(arch dav-c220-vec)
  elseif(kernel STREQUAL "loopmax_vocab")
    set(arch dav-c220)
  endif()
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/${kernel}.o")
  add_custom_command(OUTPUT "${obj}.inc"
    COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -O3 -std=c++17 -x cce
            --cce-aicore-arch=${arch} --cce-aicore-only
            -c "${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.cpp" -o "${obj}"
    COMMAND "${CMAKE_COMMAND}" "-DOBJECT=${obj}" "-DNAME=${kernel}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    DEPENDS "${kernel}.cpp" ${huginn_headers} embed.cmake VERBATIM)
  list(APPEND huginn_images "${obj}.inc")
endforeach()
add_library(huginn_c220 SHARED launcher.cpp ${huginn_images})
target_include_directories(huginn_c220 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_directories(huginn_c220 PRIVATE ${TORCH_LIBRARY_DIRS} ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(huginn_c220 PRIVATE ${TORCH_LIBRARIES} torch_npu ascendcl)
install(TARGETS huginn_c220 DESTINATION ${VLLM_ASCEND_INSTALL_PATH} COMPONENT huginn)
