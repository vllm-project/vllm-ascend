# SPDX-License-Identifier: Apache-2.0
# Standalone build for the optional AscendStore bridge.
cmake_minimum_required(VERSION 3.16)
project(threefs_bridge LANGUAGES CXX)

set(THREEFS_SDK_ROOT "" CACHE PATH "3FS KVCache SDK installation prefix")
find_path(THREEFS_INCLUDE_DIR KvCacheLib.h HINTS "${THREEFS_SDK_ROOT}/include")
find_library(THREEFS_LIBRARY hf3fs_kvcache HINTS "${THREEFS_SDK_ROOT}/lib" "${THREEFS_SDK_ROOT}/lib64")
if(NOT THREEFS_INCLUDE_DIR OR NOT THREEFS_LIBRARY)
    message(FATAL_ERROR "Set THREEFS_SDK_ROOT to the prefix containing KvCacheLib.h and libhf3fs_kvcache")
endif()

add_library(threefs SHARED bridge.cpp)
target_compile_features(threefs PRIVATE cxx_std_20)
target_include_directories(threefs PRIVATE "${THREEFS_INCLUDE_DIR}")
target_link_libraries(threefs PRIVATE "${THREEFS_LIBRARY}")
