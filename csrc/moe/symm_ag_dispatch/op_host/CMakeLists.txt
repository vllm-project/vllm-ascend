# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0
# ----------------------------------------------------------------------------

if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        symm_ag_dispatch_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME SymmAgDispatch
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -mllvm -enable-hiipu-vf-loop-unroll
            -mllvm -cce-aicore-dcpreload-args=false
            --cce-disable-vf-stack-reserved-ubuf
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OPTYPE symm_ag_dispatch
        ACLNNTYPE aclnn
    )
endif()
