if (ENABLE_C8_MTP_OPS)
    get_filename_component(_repo "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
    add_ops_compile_options(OP_NAME A5CopySfaMtpC8 OPTIONS --cce-auto-sync=off
        -Wno-deprecated-declarations --op_relocatable_kernel_binary=true
        -I${_repo} -I${CMAKE_CURRENT_SOURCE_DIR}/../sparse_tail_attention_mtp_c8/op_kernel)
    foreach (_target op_host_aclnn optiling opsproto)
        target_sources(${_target} PRIVATE op_host/a5_copy_sfa_mtp_c8.cpp)
        target_include_directories(${_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${CMAKE_CURRENT_SOURCE_DIR}/../sparse_tail_attention_mtp_c8/op_host)
    endforeach ()
endif ()
