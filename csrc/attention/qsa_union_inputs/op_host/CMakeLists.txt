# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE qsa_union_inputs_def.cpp)
endif()

# A2/A3/A5 kernel manages pipe synchronization manually (--cce-auto-sync=off).
# Ascend310P (arch20 / dav-m200) kernel relies on compiler auto-sync (--cce-auto-sync=on),
# matching other 310P/auto-sync operators in this repo (e.g. recurrent_gated_delta_rule_v310).
add_ops_compile_options(
    OP_NAME QsaUnionInputs
    COMPUTE_UNIT ascend910b1 ascend910_9391 ascend950
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
)
add_ops_compile_options(
    OP_NAME QsaUnionInputs
    COMPUTE_UNIT ascend310p3
    OPTIONS --cce-auto-sync=on -Wno-deprecated-declarations
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE qsa_union_inputs ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()
