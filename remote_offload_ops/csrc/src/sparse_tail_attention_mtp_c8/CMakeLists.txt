# Internal vendor snapshot: github.com/xiaohu9/nanovllm-DSA-offload.

if (ENABLE_C8_MTP_OPS)
    add_ops_compile_options(
        OP_NAME A5SparseTailAttentionMtpC8
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                --op_relocatable_kernel_binary=true
    )
    target_sources(op_host_aclnn PRIVATE
        op_host/a5_sparse_tail_attention_mtp_c8.cpp
    )
    target_sources(optiling PRIVATE
        op_host/kv_quant_sparse_flash_attention_mtp_tiling.cpp
    )
    target_sources(opsproto PRIVATE
        op_host/kv_quant_sparse_flash_attention_mtp_infershape.cpp
    )
    foreach (_target op_host_aclnn optiling opsproto)
        target_include_directories(${_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            ${CMAKE_CURRENT_SOURCE_DIR}/../common/op_host
        )
    endforeach ()
endif ()
