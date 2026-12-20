# SPDX-License-Identifier: Apache-2.0

if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

file(GLOB operators RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/moonep_*")
foreach(op IN LISTS operators)
    if(ASCEND_OP_NAME AND NOT ASCEND_OP_NAME MATCHES "^(all|ALL)$" AND NOT op IN_LIST ASCEND_OP_NAME)
        continue()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${op}/CMakeLists.txt")
        add_subdirectory("${op}")
    endif()
endforeach()
