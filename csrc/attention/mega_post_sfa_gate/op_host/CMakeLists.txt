# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE mega_post_sfa_gate_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME MegaPostSfaGate
    OPTIONS --cce-auto-sync=off -D__ASC_FTZ__ -Wno-deprecated-declarations
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE mega_post_sfa_gate ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

if(ASCEND_COMPUTE_UNIT STREQUAL "ascend910_93")
    add_ops_tiling_keys(OP_NAME MegaPostSfaGate COMPUTE_UNIT ${ASCEND_COMPUTE_UNIT} TILING_KEYS 0)
else()
    add_ops_tiling_keys(OP_NAME MegaPostSfaGate COMPUTE_UNIT ${ASCEND_COMPUTE_UNIT} TILING_KEYS 0 1 2)
endif()
