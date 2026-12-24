# Internal vendor snapshot: github.com/xiaohu9/nanovllm-DSA-offload.

if (ENABLE_C8_MTP_OPS)
    add_ops_compile_options(
        OP_NAME A5KvcacheScatterCopyC8
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                --op_relocatable_kernel_binary=true
    )
    foreach (_target op_host_aclnn optiling opsproto)
        target_sources(${_target} PRIVATE
            op_host/a5_kvcache_scatter_copy_c8.cpp
        )
        target_include_directories(${_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
        )
    endforeach ()
endif ()
