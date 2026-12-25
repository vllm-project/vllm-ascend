# SPDX-License-Identifier: Apache-2.0
# Optional A5 extension. Keep the V7 ABI out of the default wheel and other SoCs.
cmake_minimum_required(VERSION 3.20)
find_package(ASC REQUIRED)
project(hisparse_ccu LANGUAGES ASC CXX)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_path(CCU_INCLUDE ccu_memcpy.h HINTS "${CCU_ROOT}/include" REQUIRED)
find_library(CCU_LIBRARY ccu_memcpy HINTS "${CCU_ROOT}/build/lib" REQUIRED)
add_library(_hisparse_ccu SHARED prefetch.cpp plan.asc)
target_include_directories(_hisparse_ccu PRIVATE "$ENV{ASCEND_HOME_PATH}/include" "${CCU_INCLUDE}")
target_compile_options(_hisparse_ccu PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>)
target_link_libraries(_hisparse_ccu PRIVATE pybind11::module "${CCU_LIBRARY}" "$ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so" pthread)
set_target_properties(_hisparse_ccu PROPERTIES PREFIX "" CXX_STANDARD 17 LINKER_LANGUAGE ASC)
