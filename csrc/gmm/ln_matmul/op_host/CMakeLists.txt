# SPDX-License-Identifier: Apache-2.0
if(NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE ln_matmul_def.cpp)
endif()

# 混合核 1:2 KFC, LN(AIV) 与 MatMul(AIC) 由 kernel 内 SyncAll/IterateAll 手动跨核握手 -> auto-sync 必须 OFF.
add_ops_compile_options(
    OP_NAME LNMatmul
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
)

# 0: transpose_weight=false, 1: transpose_weight=true
add_ops_tiling_keys(
    OP_NAME LNMatmul
    TILING_KEYS 0 1
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE ln_matmul ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()
