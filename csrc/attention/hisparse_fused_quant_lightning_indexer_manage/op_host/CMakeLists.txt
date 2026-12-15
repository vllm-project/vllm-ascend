# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE hisparse_fused_quant_lightning_indexer_manage_def.cpp)
    if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        target_compile_definitions(op_host_aclnnInner PRIVATE VLLM_HISPARSE_LIM_ARCH35)
    endif()
endif()

add_ops_compile_options(
    OP_NAME HisparseFusedQuantLightningIndexerManage
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations -Werror
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
            --op_relocatable_kernel_binary=true
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_fused_quant_lightning_indexer_manage ACLNNTYPE aclnn_inner)
    if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        target_compile_definitions(${OPHOST_NAME}_infer_obj PRIVATE VLLM_HISPARSE_LIM_ARCH35)
        target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE VLLM_HISPARSE_LIM_ARCH35)
        target_compile_definitions(${OPHOST_NAME}_opdef_aclnn_inner_obj INTERFACE VLLM_HISPARSE_LIM_ARCH35)
    endif()
endif()
