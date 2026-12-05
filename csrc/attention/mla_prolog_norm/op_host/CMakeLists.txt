add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        mla_prolog_norm_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME MlaPrologNorm
    OPTIONS
        --cce-auto-sync=on
        -Wno-deprecated-declarations
        -Werror
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE mla_prolog_norm
        ACLNNTYPE aclnn_exclude
    )
endif()
