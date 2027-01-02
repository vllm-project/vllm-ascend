# SPDX-License-Identifier: Apache-2.0
# 从 CPU 侧请求到 HBM 回包的独立库。可单独构建，也可由调用方通过 add_subdirectory 引入。
cmake_minimum_required(VERSION 3.18)
project(host_sdma LANGUAGES CXX)

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN 安装目录")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "请先加载 CANN 环境或指定 -DASCEND_CANN_PACKAGE_PATH=<CANN 目录>")
endif()

unset(ACL_INCLUDE_DIR CACHE)
unset(ASCENDCL_LIBRARY CACHE)
find_path(ACL_INCLUDE_DIR acl/acl.h
    PATHS "${ASCEND_CANN_PACKAGE_PATH}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ASCENDCL_LIBRARY ascendcl
    PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64" NO_DEFAULT_PATH REQUIRED)
find_package(Threads REQUIRED)

add_library(host_sdma STATIC sdma_selection.cpp sdma_transport.cpp
    remote_kv_store.cpp remote_store_control.cpp remote_store_binding.cpp)
set_target_properties(host_sdma PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(host_sdma PUBLIC cxx_std_17)
target_compile_options(host_sdma PRIVATE -Wall -Wextra)
target_include_directories(host_sdma PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(host_sdma SYSTEM PUBLIC "${ACL_INCLUDE_DIR}")
target_link_libraries(host_sdma PUBLIC "${ASCENDCL_LIBRARY}" Threads::Threads)
