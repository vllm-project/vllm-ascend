# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE qmla_fast_meta_def.cpp)
endif()
add_ops_compile_options(OP_NAME QmlaFastMeta OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations)
if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE qmla_fast_meta ACLNNTYPE aclnn)
endif()
