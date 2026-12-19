# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE device_all_to_all_v_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME DeviceAllToAllV
    OPTIONS --cce-auto-sync=on -Wno-deprecated-declarations -DHCCL_COMM
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE device_all_to_all_v ACLNNTYPE aclnn_inner)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel)
endif()
