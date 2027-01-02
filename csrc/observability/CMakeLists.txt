cmake_minimum_required(VERSION 3.18)

# CPU tests build this directory directly, without Torch or the Ascend toolchain.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(token_repeat LANGUAGES CXX)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
endif()

pybind11_add_module(token_repeat_native NO_EXTRAS token_repeat.cpp)
# Keep Torch's bundled pybind11 from shadowing the headers from pybind11::module.
set_property(TARGET token_repeat_native PROPERTY INCLUDE_DIRECTORIES "")
set_target_properties(token_repeat_native PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
# Threshold comparisons require IEEE floating-point semantics.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(token_repeat_native PRIVATE -O3 -fno-fast-math)
endif()
install(TARGETS token_repeat_native DESTINATION .)
