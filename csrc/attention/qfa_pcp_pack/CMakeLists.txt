# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
set(CMAKE_ASC_ARCHITECTURES dav-2201)
set(CMAKE_ASC_RUN_MODE npu)
find_package(ASC REQUIRED HINTS "$ENV{ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
project(qfa_pcp LANGUAGES ASC CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
    "import torch,torch_npu,pathlib; print(pathlib.Path(torch.__file__).parent); print(pathlib.Path(torch_npu.__file__).parent); print(int(torch.compiled_with_cxx11_abi()))"
    OUTPUT_VARIABLE paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" paths "${paths}")
list(GET paths -3 PT)
list(GET paths -2 NPU)
list(GET paths -1 ABI)
add_library(qfa_pcp SHARED stage.asc binding.cpp)
target_include_directories(qfa_pcp PRIVATE ${Python3_INCLUDE_DIRS} ${PT}/include
    ${PT}/include/torch/csrc/api/include ${NPU}/include ${NPU}/..)
target_compile_definitions(qfa_pcp PRIVATE _GLIBCXX_USE_CXX11_ABI=${ABI})
target_link_directories(qfa_pcp PRIVATE $ENV{ASCEND_HOME_PATH}/lib64 ${PT}/lib ${NPU}/lib)
target_link_libraries(qfa_pcp PRIVATE torch_npu torch_cpu torch c10 ascendcl runtime)
target_compile_features(qfa_pcp PRIVATE cxx_std_17)
set_target_properties(qfa_pcp PROPERTIES LINKER_LANGUAGE ASC)
