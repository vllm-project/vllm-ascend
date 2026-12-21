# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    set(hy4_kv_quant_sparse_flash_attention_depends attention/common CACHE INTERNAL "HY4 QSFA kernel dependencies")
    target_sources(op_host_aclnn PRIVATE hy4_kv_quant_sparse_flash_attention_def.cpp)
endif()
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hy4_kv_quant_sparse_flash_attention ACLNNTYPE aclnn)
endif()
add_ops_compile_options(
    OP_NAME Hy4KvQuantSparseFlashAttention
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)
