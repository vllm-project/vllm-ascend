cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(moe_gmm_finalize_allreduce LANGUAGES NONE)
endif()

# The binding configure step follows the kernel build, which generates its
# launch header. Keep both phases and their installation in this one file.
if(NOT MOE_GMM_BUILD_PHASE)
    set(MOE_GMM_BUILD_PHASE "wrapper")
endif()
if(NOT SOC_VERSION)
    if(DEFINED ENV{ASCEND_SOC_VERSION})
        set(SOC_VERSION "$ENV{ASCEND_SOC_VERSION}")
    else()
        set(SOC_VERSION "Ascend910_9382")
    endif()
endif()
if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(ASCEND_HOME_PATH)
        set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
if(NOT DEFINED MOE_GMM_FINALIZE_INSTALL_DIR)
    if(DEFINED VLLM_ASCEND_INSTALL_PATH)
        set(MOE_GMM_FINALIZE_INSTALL_DIR "${VLLM_ASCEND_INSTALL_PATH}")
    else()
        set(MOE_GMM_FINALIZE_INSTALL_DIR "vllm_ascend")
    endif()
endif()

# Propagate install-time --prefix/DESTDIR and keep the kernel's final RPATH.
function(moe_install_subproject directory)
    set(_moe_directory "${directory}")
    set(_moe_install_code [=[
        set(_command "@CMAKE_COMMAND@" --install "@_moe_directory@"
            --prefix "${CMAKE_INSTALL_PREFIX}" --component moe_gmm_finalize_allreduce_C)
        if(CMAKE_INSTALL_CONFIG_NAME)
            list(APPEND _command --config "${CMAKE_INSTALL_CONFIG_NAME}")
        endif()
        execute_process(COMMAND ${_command} RESULT_VARIABLE _result)
        if(NOT _result EQUAL 0)
            message(FATAL_ERROR "Installing the fused MoE native libraries failed: ${_result}")
        endif()
    ]=])
    string(CONFIGURE "${_moe_install_code}" _moe_install_code @ONLY)
    install(CODE "${_moe_install_code}" COMPONENT moe_gmm_finalize_allreduce_C)
endfunction()

if(MOE_GMM_BUILD_PHASE STREQUAL "wrapper")
    string(TOLOWER "${SOC_VERSION}" _moe_soc)
    set(_moe_default OFF)
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR _moe_soc MATCHES "^ascend910_93")
        set(_moe_default ON)
    endif()
    option(VLLM_ASCEND_BUILD_FUSED_MOE "Build the Atlas A3 B1 W8A8 fused MoE operator" ${_moe_default})
    if(NOT VLLM_ASCEND_BUILD_FUSED_MOE)
        return()
    endif()
    if(NOT _moe_soc MATCHES "^ascend910_93")
        message(FATAL_ERROR "The fused MoE kernel supports Atlas A3 (ascend910_93*) only")
    endif()
    if(NOT Python3_EXECUTABLE)
        if(PYTHON_EXECUTABLE)
            set(Python3_EXECUTABLE "${PYTHON_EXECUTABLE}")
        elseif(VLLM_PYTHON_PATH)
            set(Python3_EXECUTABLE "${VLLM_PYTHON_PATH}")
        endif()
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    if(NOT pybind11_DIR)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            RESULT_VARIABLE _result OUTPUT_VARIABLE pybind11_DIR
            ERROR_VARIABLE _error OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(NOT _result EQUAL 0)
            message(FATAL_ERROR "pybind11 is required for ${Python3_EXECUTABLE}: ${_error}")
        endif()
    endif()
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    set(_args
        "-DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}"
        "-DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_INSTALL_PREFIX}"
        "-DMOE_GMM_FINALIZE_INSTALL_DIR:STRING=${MOE_GMM_FINALIZE_INSTALL_DIR}"
        "-DASCEND_CANN_PACKAGE_PATH:PATH=${ASCEND_CANN_PACKAGE_PATH}"
        "-DSOC_VERSION:STRING=${SOC_VERSION}")
    foreach(_var CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_MAKE_PROGRAM CMAKE_TOOLCHAIN_FILE)
        if(DEFINED ${_var} AND NOT "${${_var}}" STREQUAL "")
            list(APPEND _args "-D${_var}:FILEPATH=${${_var}}")
        endif()
    endforeach()
    include(ExternalProject)
    set(_kernel_build "${CMAKE_CURRENT_BINARY_DIR}/device")
    set(_binding_build "${CMAKE_CURRENT_BINARY_DIR}/host")
    ExternalProject_Add(moe_gmm_finalize_kernel_build
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" BINARY_DIR "${_kernel_build}"
        CMAKE_ARGS ${_args} "-DMOE_GMM_BUILD_PHASE:STRING=kernel"
        BUILD_ALWAYS TRUE INSTALL_COMMAND "")
    ExternalProject_Add(moe_gmm_finalize_binding_build
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" BINARY_DIR "${_binding_build}"
        CMAKE_ARGS ${_args} "-DMOE_GMM_BUILD_PHASE:STRING=binding"
            "-DPython3_EXECUTABLE:FILEPATH=${Python3_EXECUTABLE}"
            "-Dpybind11_DIR:PATH=${pybind11_DIR}"
            "-DKERNEL_BUILD_DIR:PATH=${_kernel_build}"
        DEPENDS moe_gmm_finalize_kernel_build BUILD_ALWAYS TRUE INSTALL_COMMAND "")
    add_custom_target(moe_gmm_finalize_allreduce_C DEPENDS moe_gmm_finalize_binding_build)
    if(TARGET vllm_ascend_C)
        add_dependencies(vllm_ascend_C moe_gmm_finalize_allreduce_C)
    endif()
    moe_install_subproject("${_binding_build}")
    return()
endif()

project(moe_gmm_finalize_native LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MOE_GMM_BUILD_PHASE STREQUAL "kernel")
    set(RUN_MODE "npu")
    foreach(_layout tools/tikcpp/ascendc_kernel_cmake compiler/tikcpp/ascendc_kernel_cmake
                    ascendc_devkit/tikcpp/samples/cmake)
        if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${_layout}/ascendc.cmake")
            set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${_layout}")
            break()
        endif()
    endforeach()
    if(NOT ASCENDC_CMAKE_DIR)
        message(FATAL_ERROR "ascendc.cmake was not found under ${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    ascendc_library(moe_gmm_finalize_allreduce_kernel SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/moe_gmm_finalize_allreduce.cpp")
    ascendc_compile_definitions(moe_gmm_finalize_allreduce_kernel PRIVATE ASCENDC_DUMP=0)
    set(_includes "${CMAKE_CURRENT_SOURCE_DIR}" "${ASCEND_CANN_PACKAGE_PATH}/include")
    target_include_directories(moe_gmm_finalize_allreduce_kernel PRIVATE ${_includes})
    ascendc_include_directories(moe_gmm_finalize_allreduce_kernel PRIVATE ${_includes})
    target_link_options(moe_gmm_finalize_allreduce_kernel PRIVATE "-Wl,--as-needed")
    set_target_properties(moe_gmm_finalize_allreduce_kernel PROPERTIES INSTALL_RPATH "\$ORIGIN")
    install(TARGETS moe_gmm_finalize_allreduce_kernel LIBRARY
        DESTINATION "${MOE_GMM_FINALIZE_INSTALL_DIR}" COMPONENT moe_gmm_finalize_allreduce_C)
elseif(MOE_GMM_BUILD_PHASE STREQUAL "binding")
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 REQUIRED)
    # Both libraries must come from the selected CANN: MC2 resource creation
    # is exported by HCCL, and IPC window queries by HCOMM in CANN 9.3.
    set(_cann_lib_dirs "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64")
    unset(MOE_HCCL_LIBRARY CACHE)
    unset(MOE_HCOMM_LIBRARY CACHE)
    find_library(MOE_HCCL_LIBRARY NAMES hccl PATHS ${_cann_lib_dirs} NO_DEFAULT_PATH)
    find_library(MOE_HCOMM_LIBRARY NAMES hcomm PATHS ${_cann_lib_dirs} NO_DEFAULT_PATH)
    if(NOT MOE_HCCL_LIBRARY OR NOT MOE_HCOMM_LIBRARY)
        message(FATAL_ERROR "Fused MoE requires HCCL/HCOMM from CANN 9.3 under ${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    unset(MOE_KERNEL_LIBRARY CACHE)
    find_file(MOE_KERNEL_LIBRARY NAMES libmoe_gmm_finalize_allreduce_kernel.so
        PATHS "${KERNEL_BUILD_DIR}/lib" "${KERNEL_BUILD_DIR}/lib64" NO_DEFAULT_PATH)
    unset(MOE_KERNEL_INCLUDE_DIR CACHE)
    unset(MOE_KERNEL_INCLUDE_DIR)
    set(_header "aclrtlaunch_moe_gmm_finalize_allreduce.h")
    set(_candidates "${KERNEL_BUILD_DIR}/include/moe_gmm_finalize_allreduce_kernel/${_header}"
        "${KERNEL_BUILD_DIR}/include/kernels/${_header}" "${KERNEL_BUILD_DIR}/include/${_header}")
    file(GLOB_RECURSE _generated "${KERNEL_BUILD_DIR}/${_header}")
    list(SORT _generated)
    list(APPEND _candidates ${_generated})
    foreach(_candidate IN LISTS _candidates)
        if(EXISTS "${_candidate}" AND NOT IS_DIRECTORY "${_candidate}")
            get_filename_component(MOE_KERNEL_INCLUDE_DIR "${_candidate}" DIRECTORY)
            break()
        endif()
    endforeach()
    if(NOT MOE_KERNEL_LIBRARY OR NOT MOE_KERNEL_INCLUDE_DIR)
        message(FATAL_ERROR "The paired fused MoE kernel library/launch header is missing; build the kernel first")
    endif()
    get_filename_component(_library_dir "${MOE_KERNEL_LIBRARY}" DIRECTORY)
    pybind11_add_module(moe_gmm_finalize_allreduce_C binding.cpp)
    target_compile_options(moe_gmm_finalize_allreduce_C PRIVATE -O2 -Wall -Wextra -D_GLIBCXX_USE_CXX11_ABI=0)
    target_include_directories(moe_gmm_finalize_allreduce_C PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ASCEND_CANN_PACKAGE_PATH}/include" "${MOE_KERNEL_INCLUDE_DIR}")
    target_link_directories(moe_gmm_finalize_allreduce_C PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
    target_link_libraries(moe_gmm_finalize_allreduce_C PRIVATE
        Python3::Module pybind11::module ascendcl "${MOE_KERNEL_LIBRARY}"
        "${MOE_HCCL_LIBRARY}" "${MOE_HCOMM_LIBRARY}")
    set_target_properties(moe_gmm_finalize_allreduce_C PROPERTIES
        BUILD_RPATH "${_library_dir};\$ORIGIN;${ASCEND_CANN_PACKAGE_PATH}/lib64" INSTALL_RPATH "\$ORIGIN")
    moe_install_subproject("${KERNEL_BUILD_DIR}")
    install(TARGETS moe_gmm_finalize_allreduce_C LIBRARY
        DESTINATION "${MOE_GMM_FINALIZE_INSTALL_DIR}" COMPONENT moe_gmm_finalize_allreduce_C)
else()
    message(FATAL_ERROR "Unknown fused MoE build phase: ${MOE_GMM_BUILD_PHASE}")
endif()
