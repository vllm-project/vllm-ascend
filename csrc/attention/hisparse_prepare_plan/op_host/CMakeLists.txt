# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()
add_op_to_compiled_list()
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE hisparse_prepare_plan ACLNNTYPE aclnn)
    add_subdirectory(../op_kernel_aicpu ${CMAKE_CURRENT_BINARY_DIR}/aicpu)
endif()
