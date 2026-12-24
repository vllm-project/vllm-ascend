# Copyright (c) 2026 Huawei Technologies Co., Ltd.

if (ENABLE_LOCAL_AIV)
    add_ops_compile_options(
        OP_NAME ScatterIoFromStagingC8
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                --op_relocatable_kernel_binary=true
    )

    target_sources(op_host_aclnn PRIVATE
        op_host/scatter_io_from_staging_c8_def.cpp
    )
    target_sources(optiling PRIVATE
        op_host/scatter_io_from_staging_c8_tiling.cpp
    )
    target_include_directories(optiling PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    )
    target_sources(opsproto PRIVATE
        op_host/scatter_io_from_staging_c8_proto.cpp
    )
endif ()
