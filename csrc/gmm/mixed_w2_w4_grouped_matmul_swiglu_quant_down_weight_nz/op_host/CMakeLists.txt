# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if(BUILD_OPEN_PROJECT)
    set(mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_depends gmm/common CACHE INTERNAL
        "Dependencies for mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz")
    target_sources(op_host_aclnnExc PRIVATE
        mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_def.cpp)

    # Match the standalone kernel code-generation options. The framework
    # still selects the architecture and builds/links the mixed AIC/AIV kernel.
    # These are per-operator kernel options, not Host C++ compiler options.
    add_ops_compile_options(
        OP_NAME MixedW2W4GroupedMatmulSwigluQuantDownWeightNz
        OPTIONS
            -O3
            -g
            -std=c++17
            --cce-auto-sync=off
            --cce-simd-vf-fusion=true
            -Xclang -fcce-vf-vl=256
            -DENABLE_MOVVP
            -DPERF_API_NORM
            -mllvm -cce-aicore-function-stack-size=0x4000
            -mllvm -cce-aicore-addr-transform=true
            -mllvm -cce-aicore-or-combine=false
            -mllvm -instcombine-code-sinking=false
            -mllvm -cce-aicore-jump-expand=true
            -mllvm -cce-aicore-mask-opt=false
            -mllvm -cce-aicore-dcci-before-kernel-end=false
            -mllvm -cce-aicore-dcci-insert-for-scalar=false
            -mllvm -api-deps-filter
            -Wno-deprecated-declarations
            -Werror)
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz
        ACLNNTYPE aclnn_exclude)
endif()
