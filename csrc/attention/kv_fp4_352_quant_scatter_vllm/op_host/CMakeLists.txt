# Licensed under CANN Open Software License Agreement Version 2.0.
add_op_to_compiled_list()
if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE kv_fp4352_quant_scatter_vllm_def.cpp)
endif()
add_ops_compile_options(OP_NAME KvFp4352QuantScatterVllm
    OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations
            --op_relocatable_kernel_binary=true)
if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE kv_fp4_352_quant_scatter_vllm ACLNNTYPE aclnn)
endif()
