# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE causal_conv1d_update_packed_qkv_beta_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME CausalConv1dUpdatePackedQkvBeta
    OPTIONS --cce-auto-sync=off -D__ASC_FTZ__ -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE causal_conv1d_update_packed_qkv_beta ACLNNTYPE aclnn)
endif()
