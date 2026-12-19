# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_fused_scatter_copy_quant_sparse_flash_attention_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME HisparseFusedScatterCopyQuantSparseFlashAttention
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_fused_scatter_copy_quant_sparse_flash_attention ACLNNTYPE aclnn)
endif()
