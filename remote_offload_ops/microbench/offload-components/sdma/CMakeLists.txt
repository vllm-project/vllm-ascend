# SPDX-License-Identifier: Apache-2.0
# 直接链接生产 Host H2D 库，基准只负责构造输入、管理测试设备和校验结果。
cmake_minimum_required(VERSION 3.18)
project(sdma_bench LANGUAGES CXX)

add_subdirectory(../../../host_offload host_offload)
add_executable(sdma_bench sdma_bench.cpp benchmark_device.cpp)
target_compile_options(sdma_bench PRIVATE -Wall -Wextra)
target_link_libraries(sdma_bench PRIVATE host_sdma)
