# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE vllm_ascend_lightning_indexer_v2_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME VllmAscendLightningIndexerV2
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE vllm_ascend_lightning_indexer_v2 ACLNNTYPE aclnn)
endif()
