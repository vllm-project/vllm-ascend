# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# add_ops_compile_options(
#         OP_NAME HcPre
#         OPTIONS --cce-auto-sync=off
#                 -Wno-deprecated-declarations
#                 -Werror
#                 -mllvm -cce-aicore-hoist-movemask=false
#                 --op_relocatable_kernel_binary=true
# )

# set(hc_pre_depends transformer/attention/hc_pre PARENT_SCOPE)

# target_sources(op_host_aclnn PRIVATE
#         op_host/hc_pre_def.cpp
# )

# target_sources(optiling PRIVATE
#         op_host/hc_pre_tiling.cpp
# )

# if (NOT BUILD_OPEN_PROJECT)
#     target_sources(opmaster_ct PRIVATE
#         op_host/hc_pre_tiling.cpp
#     )
# endif ()

# target_include_directories(optiling PRIVATE
#         ${CMAKE_CURRENT_SOURCE_DIR}/op_host
# )

# target_sources(opsproto PRIVATE
#         op_host/hc_pre_proto.cpp
# )

if (BUILD_OPEN_PROJECT)
    message(STATUS "=== Debug: BUILD is BUILD_OPEN_PROJECT")
    target_sources(op_host_aclnn PRIVATE
        hc_pre_def.cpp
        hc_pre_fixed_k_def.cpp
    )
        add_ops_compile_options(
                OP_NAME HcPre
                OPTIONS --cce-auto-sync=off
                        -Wno-deprecated-declarations
                        -mllvm -cce-aicore-hoist-movemask=false
                        --op_relocatable_kernel_binary=true
        )
    add_ops_compile_options(
        OP_NAME HcPreFixedK
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -mllvm -cce-aicore-hoist-movemask=false
                --op_relocatable_kernel_binary=true
    )
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    message(STATUS "=== Debug: BUILD is NOT BUILD_OPS_RTY_KERNEL")
    add_modules_sources(OPTYPE hc_pre hc_pre_fixed_k ACLNNTYPE aclnn aclnn)
endif()
