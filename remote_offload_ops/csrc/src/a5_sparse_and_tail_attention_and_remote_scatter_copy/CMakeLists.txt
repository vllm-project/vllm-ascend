# Ascend 950 sparse attention consuming raw-Hcomm token staging.

if (ENABLE_SFA_FUSION)
    add_ops_compile_options(
        OP_NAME A5SparseAndTailAttentionAndRemoteScatterCopy
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                --op_relocatable_kernel_binary=true
    )

    target_sources(op_host_aclnn PRIVATE
        op_host/a5_sparse_and_tail_attention_and_remote_scatter_copy_def.cpp
    )
    target_sources(optiling PRIVATE
        op_host/a5_sparse_and_tail_attention_and_remote_scatter_copy_tiling.cpp
    )
    target_sources(opsproto PRIVATE
        op_host/a5_sparse_and_tail_attention_and_remote_scatter_copy_proto.cpp
    )
    target_include_directories(op_host_aclnn PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    )
    target_include_directories(optiling PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    )
    target_include_directories(opsproto PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    )
endif ()
