# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(gdn_prepare LANGUAGES CXX)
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

set(obj "${CMAKE_CURRENT_BINARY_DIR}/prepare.o")
add_custom_command(OUTPUT "${obj}"
    COMMAND "${ASCEND_HOME_PATH}/bin/bisheng" -x asc --npu-arch=dav-3510 -std=c++17 -O3 -fPIC
        -c "${CMAKE_CURRENT_SOURCE_DIR}/prepare.asc" -o "${obj}"
    DEPENDS prepare.asc prepare.h VERBATIM)
add_library(gdn_prepare SHARED binding.cpp "${obj}")
target_compile_features(gdn_prepare PRIVATE cxx_std_17)
target_include_directories(gdn_prepare PRIVATE ${Python3_INCLUDE_DIRS} ${TORCH_INCLUDE_DIRS}
    ${ASCEND_HOME_PATH}/include ${TORCH_NPU_PATH}/include)
target_link_directories(gdn_prepare PRIVATE ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(gdn_prepare PRIVATE ${TORCH_LIBRARIES} torch_npu ascendc_runtime ascendcl runtime profapi)
install(TARGETS gdn_prepare DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
