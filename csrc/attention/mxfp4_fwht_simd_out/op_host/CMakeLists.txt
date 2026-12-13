# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE mxfp4_fwht_simd_out_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME Mxfp4FwhtSimdOut
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE mxfp4_fwht_simd_out ACLNNTYPE aclnn)
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE
        ../op_graph/mxfp4_fwht_simd_out_graph_infer.cpp)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()
