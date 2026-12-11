# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE
        mla_prolog_qc_qr_split_serial_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MlaPrologQcQrSplitSerial
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Werror
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE mla_prolog_qc_qr_split_serial
        ACLNNTYPE aclnn_inner
    )
endif()
