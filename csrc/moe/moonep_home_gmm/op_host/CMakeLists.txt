add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE moonep_home_gmm_def.cpp)
endif()

set(CANN_IMPL "${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/ai_core/tbe/impl")
set(GMM_ROOT "${CANN_IMPL}/ops_transformer/ascendc/grouped_matmul")
if(EXISTS "${GMM_ROOT}/op_kernel/arch35/weight_quant_basic_block/weight_quant_basic_block.h")
    set(GMM_ROOT "${GMM_ROOT}/op_kernel")
endif()
add_ops_compile_options(
    OP_NAME MoonepHomeGmm
    OPTIONS --cce-auto-sync=off
        "-I${PROJECT_SOURCE_DIR}/moe/moonep_home_gmm/op_kernel"
        "-I${GMM_ROOT}"
        "-I${GMM_ROOT}/arch35/weight_quant_basic_block"
        "-I${CANN_IMPL}/ops_nn/ascendc/weight_quant_batch_matmul_v2"
        "-I${CANN_IMPL}/ops_nn/ascendc/weight_quant_batch_matmul_v2/arch35"
        "-I${CANN_IMPL}/ops_nn/ascendc/common"
        "-I${CANN_IMPL}/ops_transformer/ascendc/common"
        "-I${CANN_IMPL}/ops_transformer/ascendc/common/op_kernel"
        "-I${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/host_api"
)
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moonep_home_gmm ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/include/ascendc/host_api")
endif()
