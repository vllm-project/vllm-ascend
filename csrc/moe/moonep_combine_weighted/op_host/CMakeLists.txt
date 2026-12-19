add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE moonep_combine_weighted_def.cpp)
endif()

set(SHMEM_DEVICE_ROOT "${PROJECT_SOURCE_DIR}/third_party/shmem/install/shmem")
add_ops_compile_options(
    OP_NAME MoonepCombineWeighted
    OPTIONS --cce-auto-sync=off
        -DUSE_SIMT -DCATLASS_ARCH=3510
        "-I${SHMEM_DEVICE_ROOT}/include"
        "-I${SHMEM_DEVICE_ROOT}/src"
        "-I${SHMEM_DEVICE_ROOT}/src/device"
        "-I${SHMEM_DEVICE_ROOT}/src/device_simt"
        "-I${PROJECT_SOURCE_DIR}/moonep/include"
        "-I${PROJECT_SOURCE_DIR}/moe/moonep_combine_weighted/op_kernel"
)
if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE moonep_combine_weighted ACLNNTYPE aclnn)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE "${PROJECT_SOURCE_DIR}/moonep/include")
endif()
