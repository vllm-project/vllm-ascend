add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE moonep_combine_publish_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME MoonepCombinePublish
    OPTIONS --cce-auto-sync=off
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moonep_combine_publish ACLNNTYPE aclnn)
endif()
