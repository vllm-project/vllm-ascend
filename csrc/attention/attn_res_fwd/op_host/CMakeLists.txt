# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_op_to_compiled_list()

set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        attn_res_fwd_def.cpp
    )
    set(ATTN_RES_FWD_OPTIONS -I${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel
        -g --cce-auto-sync=off -Wno-deprecated-declarations -Werror)
    if(CONDITION_UNIT STREQUAL "ascend950")
        list(APPEND ATTN_RES_FWD_OPTIONS -mllvm -cce-aicore-dcci-before-kernel-end=false)
    endif()
    add_ops_compile_options(OP_NAME AttnResFwd OPTIONS ${ATTN_RES_FWD_OPTIONS})
    if(CONDITION_UNIT STREQUAL "ascend910_93" OR CONDITION_UNIT STREQUAL "ascend950")
        add_ops_compile_options(OP_NAME AttnResFwdWithExpertAdd OPTIONS ${ATTN_RES_FWD_OPTIONS})
    endif()
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE attn_res_fwd ACLNNTYPE aclnn_exclude)
endif()
