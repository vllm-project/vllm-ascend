# SPDX-License-Identifier: Apache-2.0
if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        matmul_swiglu_def.cpp
    )
endif()

# Raw arch35 Mmad kernel with manual cross-core handshake -> auto-sync must be OFF.
add_ops_compile_options(
    OP_NAME MatmulSwiglu
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OPTYPE matmul_swiglu
        ACLNNTYPE aclnn
    )
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
