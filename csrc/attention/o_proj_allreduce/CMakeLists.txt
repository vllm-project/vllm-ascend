# SPDX-License-Identifier: Apache-2.0

# The ACLNN project also scans attention/*, but this is a standalone Torch library.
if(NOT PROJECT_NAME STREQUAL "vllm_ascend_C" OR NOT TARGET vllm_ascend_C)
    return()
endif()
if(NOT RUN_MODE STREQUAL "npu" OR NOT SOC_VERSION MATCHES "^ascend910_93")
    return()
endif()

# Probe the CANN 9.2.1 channel APIs without running device code. The CANN
# headers declare some communicator functions weak unless overridden.
list(APPEND CMAKE_REQUIRED_INCLUDES ${ASCEND_HOME_PATH}/include/hcomm)
list(APPEND CMAKE_REQUIRED_LIBRARIES hcomm c_sec)
list(APPEND CMAKE_REQUIRED_DEFINITIONS -DHCOMM_WEAK_SYMBOL=)
check_cxx_source_compiles([=[
    #include <hccl/hccl_comm.h>
    int main() {
        HcclRootInfo root{};
        HcclCommConfig config{};
        HcclComm comm = nullptr;
        HcclGetRootInfo(&root);
        HcclCommConfigInit(&config);
        config.hcclBufferSize = 1;
        HcclCommInitRootInfoConfig(2, &root, 0, &config, &comm);
        void *base = nullptr;
        uint64_t size = 0;
        HcclGetHcclBuffer(comm, &base, &size);
        HcclChannelDesc desc{};
        ChannelHandle channel{};
        HcclChannelDescInit(&desc, 1);
        desc.channelProtocol = COMM_PROTOCOL_HCCS;
        HcclChannelAcquire(comm, COMM_ENGINE_AICPU_TS, &desc, 1, &channel);
        HcclChannelGetHcclBuffer(comm, channel, &base, &size);
        return HcclCommDestroy(comm);
    }
]=] HAVE_O_PROJ_HCCL_CHANNELS)
if(NOT HAVE_O_PROJ_HCCL_CHANNELS)
    message(STATUS "Skipping o_proj_allreduce (CANN HCCL channel APIs unavailable)")
    return()
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
ascendc_library(o_proj_allreduce_kernel STATIC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/o_proj_allreduce.cpp)
if(TARGET o_proj_allreduce_kernel_interface)
    set_property(TARGET o_proj_allreduce_kernel_interface APPEND PROPERTY HOST_COMPILE_OPTIONS -fPIC)
endif()

add_library(vllm_ascend_o_proj_allreduce SHARED
    op_host/torch_binding.cpp
    op_host/hccl_context.cpp
    ${PROJECT_SOURCE_DIR}/csrc/kernels/compat/soc_guard.cpp)
target_include_directories(vllm_ascend_o_proj_allreduce BEFORE PRIVATE op_kernel ${ASCEND_HOME_PATH}/include/hcomm)
target_compile_definitions(vllm_ascend_o_proj_allreduce PRIVATE HCOMM_WEAK_SYMBOL=)
target_link_directories(vllm_ascend_o_proj_allreduce PRIVATE
    ${TORCH_LIBRARY_DIRS} ${TORCH_NPU_PATH}/lib ${ASCEND_HOME_PATH}/lib64)
target_link_options(vllm_ascend_o_proj_allreduce PRIVATE "LINKER:--wrap=aclrtGetSocName")
# Preserve registration-only objects emitted by the AscendC static library.
target_link_libraries(vllm_ascend_o_proj_allreduce PRIVATE
    "-Wl,--whole-archive" o_proj_allreduce_kernel "-Wl,--no-whole-archive"
    ${VLLM_ASCEND_C_COMMON_LIBS} hcomm c_sec)

add_dependencies(vllm_ascend_C vllm_ascend_o_proj_allreduce)
install(TARGETS vllm_ascend_o_proj_allreduce DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
