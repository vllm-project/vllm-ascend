# Copyright (c) 2025 Huawei Technologies Co., Ltd.

target_sources(opsproto PRIVATE
        op_host/kvcache_scatter_copy_def.cpp
        op_host/kvcache_scatter_copy_proto.cpp
)

if (BUILD_OPEN_PROJECT AND ENABLE_AICPU_KERNEL)
    set(AICPU_KERNEL_SO_NAME libkvcache_scatter_copy_aicpu_kernels.so)
    set(AICPU_KERNEL_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/aicpu)
    set(AICPU_KERNEL_OBJECTS
        ${AICPU_KERNEL_BUILD_DIR}/kvcache_scatter_copy_aicpu.o
        ${AICPU_KERNEL_BUILD_DIR}/hcomm_batch_copy_stub.o)
    set(AICPU_KERNEL_SO ${AICPU_KERNEL_BUILD_DIR}/${AICPU_KERNEL_SO_NAME})
    set(AICPU_KERNEL_SOURCE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel_aicpu/kvcache_scatter_copy_aicpu.cpp)
    set(AICPU_HCOMM_STUB_SOURCE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel_aicpu/hcomm_batch_copy_stub.cpp)
    set(AICPU_KERNEL_HEADERS
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel_aicpu/kvcache_scatter_copy_aicpu.h
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel_aicpu/kvcache_scatter_copy_aicpu_impl.h
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel_aicpu/hcomm_batch_copy.h)
    set(AICPU_KERNEL_JSON
        ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel_aicpu/kvcache_scatter_copy.json)

    if (DEFINED ENV{AICPU_CXX_COMPILER} AND NOT "$ENV{AICPU_CXX_COMPILER}" STREQUAL "")
        set(AICPU_CXX_COMPILER "$ENV{AICPU_CXX_COMPILER}")
    else ()
        find_program(AICPU_CXX_COMPILER
            NAMES aarch64-target-linux-gnu-g++ aarch64-linux-gnu-g++
            PATHS
                ${ASCEND_CANN_PACKAGE_PATH}/toolkit/toolchain/hcc/bin
                ${ASCEND_CANN_PACKAGE_PATH}/toolkit/toolchain/hcc
                ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin
            NO_DEFAULT_PATH
        )
        if (NOT AICPU_CXX_COMPILER)
            find_program(AICPU_CXX_COMPILER
                NAMES aarch64-target-linux-gnu-g++ aarch64-linux-gnu-g++)
        endif ()
    endif ()
    if (NOT AICPU_CXX_COMPILER OR NOT EXISTS ${AICPU_CXX_COMPILER})
        message(FATAL_ERROR
            "AI CPU cross compiler was not found. Set AICPU_CXX_COMPILER to "
            "aarch64-target-linux-gnu-g++ from the CANN toolkit.")
    endif ()

    set(AICPU_INCLUDE_DIRS
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu
        ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu_common/context
        ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu_common/context/common
        ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu_common/context/cpu_proto
        ${ASCEND_CANN_PACKAGE_PATH}/include/aicpu_common/context/utils
        ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/datagw/aicpu/common
        ${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/aicpu/aicpu_kernel/inc
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/aicpu
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/aicpu_common/context
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/aicpu_common/context/common
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/aicpu_common/context/cpu_proto
        ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/aicpu_common/context/utils
    )
    set(AICPU_INCLUDE_OPTIONS)
    foreach (AICPU_INCLUDE_DIR ${AICPU_INCLUDE_DIRS})
        list(APPEND AICPU_INCLUDE_OPTIONS -I${AICPU_INCLUDE_DIR})
    endforeach ()

    set(AICPU_CONTEXT_LIB_CANDIDATES
        ${ASCEND_CANN_PACKAGE_PATH}/ops_base/lib64/libaicpu_context.a
        ${ASCEND_CANN_PACKAGE_PATH}/lib64/libaicpu_context.a
        ${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/libcpu_kernels_context.a
    )
    file(GLOB AICPU_CONTEXT_ARCH_LIB_CANDIDATES
        ${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/*/libcpu_kernels_context.a)
    list(APPEND AICPU_CONTEXT_LIB_CANDIDATES ${AICPU_CONTEXT_ARCH_LIB_CANDIDATES})
    foreach (AICPU_CONTEXT_LIB_CANDIDATE ${AICPU_CONTEXT_LIB_CANDIDATES})
        if (EXISTS ${AICPU_CONTEXT_LIB_CANDIDATE})
            set(AICPU_CONTEXT_LIB ${AICPU_CONTEXT_LIB_CANDIDATE})
            break()
        endif ()
    endforeach ()
    if (NOT AICPU_CONTEXT_LIB)
        message(FATAL_ERROR
            "libaicpu_context.a was not found under ${ASCEND_CANN_PACKAGE_PATH}.")
    endif ()

    set(AICPU_PROTOBUF_LIB_CANDIDATES
        ${ASCEND_CANN_PACKAGE_PATH}/ops_base/lib64/libbase_ascend_protobuf.a
        ${ASCEND_CANN_PACKAGE_PATH}/lib64/libbase_ascend_protobuf.a
        ${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/libascend_protobuf.a
    )
    file(GLOB AICPU_PROTOBUF_ARCH_LIB_CANDIDATES
        ${ASCEND_CANN_PACKAGE_PATH}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/*/libascend_protobuf.a)
    list(APPEND AICPU_PROTOBUF_LIB_CANDIDATES ${AICPU_PROTOBUF_ARCH_LIB_CANDIDATES})
    foreach (AICPU_PROTOBUF_LIB_CANDIDATE ${AICPU_PROTOBUF_LIB_CANDIDATES})
        if (EXISTS ${AICPU_PROTOBUF_LIB_CANDIDATE})
            set(AICPU_PROTOBUF_LIB ${AICPU_PROTOBUF_LIB_CANDIDATE})
            break()
        endif ()
    endforeach ()
    if (NOT AICPU_PROTOBUF_LIB)
        message(FATAL_ERROR
            "An AI CPU protobuf archive was not found under ${ASCEND_CANN_PACKAGE_PATH}.")
    endif ()
    get_filename_component(AICPU_PROTOBUF_LIB_NAME ${AICPU_PROTOBUF_LIB} NAME)

    add_custom_command(
        OUTPUT ${AICPU_KERNEL_OBJECTS}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${AICPU_KERNEL_BUILD_DIR}
        COMMAND ${AICPU_CXX_COMPILER}
            -std=c++17
            -O2
            -fPIC
            -fstack-protector-all
            -fvisibility=hidden
            -fvisibility-inlines-hidden
            -D_GLIBCXX_USE_CXX11_ABI=1
            -D_FORTIFY_SOURCE=2
            -DDISABLE_COMPILE_V1
            ${AICPU_INCLUDE_OPTIONS}
            -c ${AICPU_KERNEL_SOURCE}
            -o ${AICPU_KERNEL_BUILD_DIR}/kvcache_scatter_copy_aicpu.o
        COMMAND ${AICPU_CXX_COMPILER}
            -std=c++17
            -O2
            -fPIC
            -fstack-protector-all
            -fvisibility=hidden
            -fvisibility-inlines-hidden
            -D_GLIBCXX_USE_CXX11_ABI=1
            -D_FORTIFY_SOURCE=2
            -DDISABLE_COMPILE_V1
            ${AICPU_INCLUDE_OPTIONS}
            -c ${AICPU_HCOMM_STUB_SOURCE}
            -o ${AICPU_KERNEL_BUILD_DIR}/hcomm_batch_copy_stub.o
        DEPENDS ${AICPU_KERNEL_SOURCE} ${AICPU_HCOMM_STUB_SOURCE} ${AICPU_KERNEL_HEADERS}
        COMMAND_EXPAND_LISTS
        VERBATIM
    )

    add_custom_command(
        OUTPUT ${AICPU_KERNEL_SO}
        COMMAND ${AICPU_CXX_COMPILER}
            -shared ${AICPU_KERNEL_OBJECTS}
            -Wl,--whole-archive
            ${AICPU_CONTEXT_LIB}
            ${AICPU_PROTOBUF_LIB}
            -Wl,--no-whole-archive
            -Wl,-Bsymbolic
            -Wl,--exclude-libs=${AICPU_PROTOBUF_LIB_NAME}
            -Wl,-z,relro,-z,now,-z,noexecstack
            -s
            -o ${AICPU_KERNEL_SO}
        DEPENDS ${AICPU_KERNEL_OBJECTS}
        VERBATIM
    )

    add_custom_target(kvcache_scatter_copy_aicpu_kernel ALL
        DEPENDS ${AICPU_KERNEL_SO})

    install(
        FILES ${AICPU_KERNEL_SO}
        DESTINATION packages/vendors/${VENDOR_NAME}/op_impl/cpu/aicpu_kernel/impl
    )
    install(
        FILES ${AICPU_KERNEL_JSON}
        DESTINATION packages/vendors/${VENDOR_NAME}/op_impl/cpu/config
        RENAME cust_aicpu_kernel.json
    )
endif ()
