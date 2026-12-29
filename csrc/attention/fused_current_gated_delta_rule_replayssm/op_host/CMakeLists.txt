# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        fused_current_gated_delta_rule_replayssm_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME FusedCurrentGatedDeltaRuleReplayssm
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Werror
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_api
        OPTYPE fused_current_gated_delta_rule_replayssm
        ACLNNTYPE aclnn_exclude
    )
endif()
