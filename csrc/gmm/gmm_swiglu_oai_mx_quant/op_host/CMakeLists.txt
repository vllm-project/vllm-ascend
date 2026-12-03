if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()

if(BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE gmm_swiglu_oai_mx_quant_def.cpp)
endif()

add_ops_compile_options(
    OP_NAME GmmSwigluOaiMxQuant
    COMPUTE_UNIT ascend950
    OPTIONS -Wno-deprecated-declarations
            -I${ASCEND_DIR}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common
            -I${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE gmm_swiglu_oai_mx_quant ACLNNTYPE aclnn_exclude)
endif()
