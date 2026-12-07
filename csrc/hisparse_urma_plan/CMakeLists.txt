# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
set(CMAKE_ASC_ARCHITECTURES "dav-3510" CACHE STRING "Ascend 950")
# The kernel entry uses TPipe and delegates to a SIMT VF via asc_vf_call.
# The pure-SIMT compile mode excludes kernel_operator.h.
set(CMAKE_ASC_ENABLE_SIMT OFF)
find_package(ASC REQUIRED)
project(hisparse_urma_plan LANGUAGES ASC CXX)

add_library(hisparse_urma_spans OBJECT spans.cpp)
target_compile_features(hisparse_urma_spans PRIVATE cxx_std_17)
set_target_properties(hisparse_urma_spans PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(hisparse_urma_plan SHARED export.asc descriptors.asc $<TARGET_OBJECTS:hisparse_urma_spans>)
target_compile_options(hisparse_urma_plan PRIVATE -O3 --cce-auto-sync=off)
target_include_directories(hisparse_urma_plan PRIVATE "${ASCEND_TOOLKIT}/include")
set_target_properties(hisparse_urma_plan PROPERTIES LINKER_LANGUAGE ASC)

set(cann_lib_dirs "${ASCEND_TOOLKIT}/lib64" "${ASCEND_TOOLKIT}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux/lib64"
    "${ASCEND_TOOLKIT}/compiler/lib64" "${ASCEND_TOOLKIT}/runtime/lib64")
find_library(cann_ascendcl NAMES ascendcl HINTS ${cann_lib_dirs} REQUIRED)
find_file(cann_ascendc_runtime NAMES libascendc_runtime.a PATHS ${cann_lib_dirs} NO_DEFAULT_PATH REQUIRED)
# The BiSheng launch stub needs GetAscendProfStatus from the static host runtime.
target_link_options(hisparse_urma_plan PRIVATE "-Wl,-u,GetAscendProfStatus" "-Wl,-z,defs")
target_link_libraries(hisparse_urma_plan PRIVATE "${cann_ascendc_runtime}")
foreach(dep IN ITEMS c_sec unified_dlog ascendalog mmpa profapi runtime ascend_dump error_manager acl_rt)
  find_library(cann_${dep} NAMES "${dep}" PATHS ${cann_lib_dirs} NO_DEFAULT_PATH)
  if(cann_${dep})
    target_link_libraries(hisparse_urma_plan PRIVATE "${cann_${dep}}")
  endif()
endforeach()
target_link_libraries(hisparse_urma_plan PRIVATE "${cann_ascendcl}")
