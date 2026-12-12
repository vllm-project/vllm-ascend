# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE fused_transpose_gated_rmsnorm_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME FusedTransposeGatedRmsnorm
    OPTIONS --cce-auto-sync=off -D__ASC_FTZ__ -Wno-deprecated-declarations
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE fused_transpose_gated_rmsnorm ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

add_ops_tiling_keys(OP_NAME FusedTransposeGatedRmsnorm COMPUTE_UNIT ascend950 TILING_KEYS 0 1 2 3 4 5 6)

add_ops_tiling_keys(OP_NAME FusedTransposeGatedRmsnorm COMPUTE_UNIT ascend910_93 TILING_KEYS 0 1 2 3)
