# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE hisparse_fused_scatter_copy_quant_sparse_flash_attention_def.cpp)
endif()

# A2 and A3 share the arch22 ISA. Only an A3-only package may use the
# grouped pre-copy loop, even if CANN reports the 910B family.
set(hisparse_copy_socs ${ASCEND_COMPUTE_UNIT})
if (hisparse_copy_socs STREQUAL "ascend910_93")
    set(hisparse_copy_sfa_target -DVLLM_HISPARSE_COPY_SFA_A3=1)
endif()

add_ops_compile_options(
    OP_NAME HisparseFusedScatterCopyQuantSparseFlashAttention
    OPTIONS ${hisparse_copy_sfa_target} --cce-auto-sync=off -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_fused_scatter_copy_quant_sparse_flash_attention ACLNNTYPE aclnn)
endif()
