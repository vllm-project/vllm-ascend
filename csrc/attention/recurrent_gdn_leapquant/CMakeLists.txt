# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(gdn_replay LANGUAGES CXX)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c
        "import importlib.util, torch; print(torch.utils.cmake_prefix_path); print(next(iter(importlib.util.find_spec('torch_npu').submodule_search_locations)))"
        OUTPUT_VARIABLE paths OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REPLACE "\n" ";" paths "${paths}")
    list(GET paths 0 CMAKE_PREFIX_PATH)
    list(GET paths 1 TORCH_NPU_PATH)
    find_package(Torch REQUIRED)
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    set(VLLM_ASCEND_INSTALL_PATH .)
elseif(NOT TARGET vllm_ascend_C)
    # The separate CANN op package also scans csrc/attention. This is a direct-launch Torch library.
    return()
endif()

set(obj "${CMAKE_CURRENT_BINARY_DIR}/decode.o")
add_custom_command(OUTPUT "${obj}"
    COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC
        -c "${CMAKE_CURRENT_SOURCE_DIR}/decode.asc" -o "${obj}"
    DEPENDS decode.asc k64.h k64_cube.h k64_refit.h project.h decode.h VERBATIM)
add_library(gdn_replay SHARED binding.cpp "${obj}")
target_compile_features(gdn_replay PRIVATE cxx_std_17)
target_include_directories(gdn_replay PRIVATE ${Python3_INCLUDE_DIRS} ${TORCH_INCLUDE_DIRS}
    ${ASCEND_HOME_PATH}/include ${TORCH_NPU_PATH}/include)
target_link_directories(gdn_replay PRIVATE ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(gdn_replay PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime profapi)
install(TARGETS gdn_replay DESTINATION ${VLLM_ASCEND_INSTALL_PATH})

# Optional SDK integration. The runtime-only wheel can lack the chunk32
# source. Only enable LeapQuant with the matching chunk32 build.
set(GDN_FLA_CHUNK32_DIR "" CACHE PATH "Directory containing the A5 FLA chunk32 kernel headers")
if(GDN_FLA_CHUNK32_DIR)
    set(fla_header "${GDN_FLA_CHUNK32_DIR}/chunk_gated_delta_rule_fwd_32.h")
    set(fla_generated "${CMAKE_CURRENT_BINARY_DIR}/gdn_chunk32.h")
    add_custom_command(OUTPUT "${fla_generated}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/adapt_chunk32.py"
                "${fla_header}" "${fla_generated}"
        DEPENDS adapt_chunk32.py "${fla_header}" VERBATIM)
    set(fla_obj "${CMAKE_CURRENT_BINARY_DIR}/prefill.o")
    add_custom_command(OUTPUT "${fla_obj}"
        COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC
            -I "${CMAKE_CURRENT_BINARY_DIR}" -I "${GDN_FLA_CHUNK32_DIR}"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/prefill.asc" -o "${fla_obj}"
        DEPENDS prefill.asc k64_refit.h project.h decode.h "${fla_generated}"
                "${GDN_FLA_CHUNK32_DIR}/chunk_gated_delta_rule_fwd_32_common.h"
                "${GDN_FLA_CHUNK32_DIR}/chunk_gated_delta_rule_fwd_32_matmul.h"
                "${GDN_FLA_CHUNK32_DIR}/chunk_gated_delta_rule_fwd_32_vf.h" VERBATIM)
    target_sources(gdn_replay PRIVATE "${fla_obj}")
    target_compile_definitions(gdn_replay PRIVATE GDN_DIRECT_PREFILL=1)
endif()
