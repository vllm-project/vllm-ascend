# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        hisparse_resolve_residency_def.cpp
    )
endif()
add_modules_sources(
    OPTYPE hisparse_resolve_residency
    ACLNNTYPE aclnn
)
# The shared callbacks only register the private entry in A5 packages that include it.
if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT AND
    (NOT ASCEND_OP_NAME OR ASCEND_OP_NAME STREQUAL "all" OR ASCEND_OP_NAME STREQUAL "ALL" OR
     "hisparse_resolve_residency_c8" IN_LIST ASCEND_OP_NAME))
    target_compile_definitions(${OPHOST_NAME}_infer_obj PRIVATE VLLM_ASCEND_HISPARSE_RESOLVER_C8)
    target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE VLLM_ASCEND_HISPARSE_RESOLVER_C8)
endif()
add_ops_compile_options(
    OP_NAME HisparseResolveResidency
    OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off
)
