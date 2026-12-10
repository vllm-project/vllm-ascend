if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
        OPTYPE mla_prolog_matmul_v3_serial
        ACLNNTYPE aclnn_inner
    )
endif()
