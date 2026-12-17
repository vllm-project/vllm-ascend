add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE moonep_prefetch_def.cpp)
endif()

set(SHMEM_DEVICE_ROOT "${PROJECT_SOURCE_DIR}/third_party/shmem/install/shmem")
add_ops_compile_options(
    OP_NAME MoonepPrefetch
    OPTIONS
        --cce-auto-sync=off
        "-I${ASCEND_CANN_PACKAGE_PATH}/include/aclnn"
        "-I${SHMEM_DEVICE_ROOT}/include"
        "-I${SHMEM_DEVICE_ROOT}/src"
        "-I${SHMEM_DEVICE_ROOT}/src/device"
        "-I${SHMEM_DEVICE_ROOT}/src/device_simt"
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moonep_prefetch ACLNNTYPE aclnn)
endif()
