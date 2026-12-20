# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()
if ("ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    set(qlih_arch_flag -DVLLM_HISPARSE_QLIH_ARCH22=1)
    # Stage the shared INT8 TopK headers for both source and binary packages.
    set(hisparse_fused_quant_lightning_indexer_hit_depends
        attention/hisparse_fused_quant_lightning_indexer_manage CACHE INTERNAL "QLIH arch22 dependencies")
    set(hisparse_fused_quant_lightning_indexer_hit_apt_depends
        ${hisparse_fused_quant_lightning_indexer_hit_depends} CACHE INTERNAL "QLIH arch22 kernel dependencies")
endif()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_fused_quant_lightning_indexer_hit_def.cpp)
    if (qlih_arch_flag)
        target_compile_definitions(op_host_aclnn PRIVATE VLLM_HISPARSE_QLIH_ARCH22=1)
    endif()
endif()

# Both mixed AI Core kernels use explicit synchronization, as does QLIM.
add_ops_compile_options(
        OP_NAME HisparseFusedQuantLightningIndexerHit
        OPTIONS ${qlih_arch_flag} --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                -mllvm -cce-vf-remove-membar=false
                -mllvm -cce-aicore-hoist-movemask=false
                --op_relocatable_kernel_binary=true
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_fused_quant_lightning_indexer_hit ACLNNTYPE aclnn)
    if (qlih_arch_flag)
        target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE VLLM_HISPARSE_QLIH_ARCH22=1)
        target_compile_definitions(${OPHOST_NAME}_opdef_aclnn_obj INTERFACE VLLM_HISPARSE_QLIH_ARCH22=1)
    endif()
endif()
