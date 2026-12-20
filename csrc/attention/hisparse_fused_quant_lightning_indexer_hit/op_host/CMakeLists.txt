# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_fused_quant_lightning_indexer_hit_def.cpp)
endif()

# The mixed AI Core / SIMT kernel uses explicit synchronization, as does QLIM.
add_ops_compile_options(
        OP_NAME HisparseFusedQuantLightningIndexerHit
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                -mllvm -cce-vf-remove-membar=false
                -mllvm -cce-aicore-hoist-movemask=false
                --op_relocatable_kernel_binary=true
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_fused_quant_lightning_indexer_hit ACLNNTYPE aclnn)
endif()
