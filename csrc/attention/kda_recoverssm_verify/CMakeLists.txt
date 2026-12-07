# SPDX-License-Identifier: Apache-2.0
# Ahead-of-time A5 kernels. Batch, strides and page count are runtime data.
if(NOT TARGET vllm_ascend_C)
  # The vendor-op build also scans attention/. This direct Torch/CANN kernel
  # belongs to the root extension build, not the ACLNN vendor package.
  return()
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_kda_out "${CMAKE_CURRENT_BINARY_DIR}/kernels")
file(MAKE_DIRECTORY "${_kda_out}")
set(_kda_bins)
foreach(_window 4 8)
  foreach(_bounded 0 1)
    foreach(_raw 0 1)
      foreach(_heads 0 96)
        set(_name "w${_window}_b${_bounded}_r${_raw}_h${_heads}")
        set(_object "${_kda_out}/${_name}.o")
        set(_binary "${_kda_out}/${_name}.aibin")
        add_custom_command(OUTPUT "${_binary}"
          COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -O2 -fPIC -std=c++17
            --npu-arch=dav-3510 -mllvm -cce-aicore-dcpreload-args=false
            "-I${ASCEND_HOME_PATH}/asc/include" "-I${ASCEND_HOME_PATH}/include"
            -DKDA_WINDOW=${_window} -DKDA_BOUNDED=${_bounded}
            -DKDA_STORE_RAW=${_raw} -DKDA_FIXED_HEADS=${_heads}
            --cce-aicore-only "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/kda_verify.asc" -o "${_object}"
          COMMAND "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin/ld.lld"
            -m aicorelinux -Ttext 0 --no-mmap-output-file "${_object}" -o "${_binary}"
          DEPENDS op_kernel/kda_verify.asc op_kernel/kda_vector.h
          VERBATIM)
        list(APPEND _kda_bins "${_binary}")
      endforeach()
    endforeach()
  endforeach()
endforeach()
set(_kda_header "${CMAKE_CURRENT_BINARY_DIR}/kda_binaries.h")
add_custom_command(OUTPUT "${_kda_header}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_binaries.py"
    "${_kda_header}" ${_kda_bins}
  DEPENDS ${_kda_bins} embed_binaries.py VERBATIM)
add_custom_target(kda_verify_binaries DEPENDS "${_kda_header}")
add_dependencies(vllm_ascend_C kda_verify_binaries)
target_sources(vllm_ascend_C PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/op_host/kda_verify.cpp")
target_include_directories(vllm_ascend_C PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_KDA_VERIFY_AOT)
