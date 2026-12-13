# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE kimi_mm_reducescatter_def.cpp)
    add_ops_compile_options(
        OP_NAME KimiMmReducescatter
        OPTIONS
            --cce-auto-sync=off
            -Wno-deprecated-declarations
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE kimi_mm_reducescatter ACLNNTYPE aclnn)
endif()
