# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    set(attn_res_fwd_with_expert_add_depends attention/attn_res_fwd CACHE INTERNAL
        "Dependencies for AttnResFwdWithExpertAdd")
    set(attn_res_fwd_with_expert_add_apt_depends ${attn_res_fwd_with_expert_add_depends} CACHE INTERNAL
        "Kernel dependencies for AttnResFwdWithExpertAdd")
    target_sources(op_host_aclnnExc PRIVATE attn_res_fwd_with_expert_add_def.cpp)
    set(ATTN_RES_EXPERT_ADD_OPTIONS -g --cce-auto-sync=off -Wno-deprecated-declarations -Werror)
    if (ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
        list(APPEND ATTN_RES_EXPERT_ADD_OPTIONS -mllvm -cce-aicore-dcci-before-kernel-end=false)
    endif()
    add_ops_compile_options(OP_NAME AttnResFwdWithExpertAdd OPTIONS ${ATTN_RES_EXPERT_ADD_OPTIONS})
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE attn_res_fwd_with_expert_add ACLNNTYPE aclnn_exclude)
endif()
