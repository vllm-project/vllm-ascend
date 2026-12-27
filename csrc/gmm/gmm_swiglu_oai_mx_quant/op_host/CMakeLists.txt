if(NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

# Public CANN toolkits without the ops-tensor package do not ship the blaze and tensor_api
# headers required by gmm_swiglu_oai_mx_quant kernels. Skip this operator instead of failing
# the whole A5 custom ops build when those headers are unavailable.
# TODO: Drop this gate once public CANN toolkits bundle ops-tensor headers; tracked in https://github.com/vllm-project/vllm-ascend/issues/27505
set(_GMM_SWIGLU_INC_CANDIDATES
    "${ASCEND_DIR}/ops_tensor/include"
    "${ASCEND_DIR}/include/ops_tensor/include"
    "${ASCEND_DIR}/include"
    "${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include")
if(DEFINED ENV{CPATH} AND NOT "$ENV{CPATH}" STREQUAL "")
    string(REPLACE ":" ";" _GMM_SWIGLU_CPATH "$ENV{CPATH}")
    list(APPEND _GMM_SWIGLU_INC_CANDIDATES ${_GMM_SWIGLU_CPATH})
endif()

set(_GMM_SWIGLU_INC_DIR "")
foreach(_inc_dir IN LISTS _GMM_SWIGLU_INC_CANDIDATES)
    if(EXISTS "${_inc_dir}/blaze/gemm/block/block_mmad_qgmm_mx.h"
            AND EXISTS "${_inc_dir}/blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
            AND EXISTS "${_inc_dir}/blaze/gemm/policy/dispatch_policy.h"
            AND EXISTS "${_inc_dir}/blaze/gemm/kernel/kernel_qgmm_swiglu_mx.h"
            AND EXISTS "${_inc_dir}/blaze/gemm/utils/common_utils.h"
            AND EXISTS "${_inc_dir}/blaze/gemm/utils/layout_utils.h"
            AND EXISTS "${_inc_dir}/blaze/epilogue/tile/compute.h"
            AND EXISTS "${_inc_dir}/tensor_api/tensor.h")
        set(_GMM_SWIGLU_INC_DIR "${_inc_dir}")
        break()
    endif()
endforeach()

if("${_GMM_SWIGLU_INC_DIR}" STREQUAL "")
    message(STATUS "Skipping gmm_swiglu_oai_mx_quant: ops-tensor (blaze/tensor_api) headers not found in CANN toolkit")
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
            -I${_GMM_SWIGLU_INC_DIR}
)

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(OPTYPE gmm_swiglu_oai_mx_quant ACLNNTYPE aclnn_exclude)
endif()
