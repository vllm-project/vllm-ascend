# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

include_guard(GLOBAL)

if(NOT DEFINED VLLM_ASCEND_BUILD_CACHE_DIR OR "${VLLM_ASCEND_BUILD_CACHE_DIR}" STREQUAL "")
    if(DEFINED ENV{VLLM_ASCEND_BUILD_CACHE_DIR} AND NOT "$ENV{VLLM_ASCEND_BUILD_CACHE_DIR}" STREQUAL "")
        set(
            VLLM_ASCEND_BUILD_CACHE_DIR
            "$ENV{VLLM_ASCEND_BUILD_CACHE_DIR}"
            CACHE PATH
            "vLLM-Ascend local build cache directory"
        )
    else()
        # CMAKE_SOURCE_DIR is csrc for this build. Keep this default aligned
        # with csrc/build.sh and Docker restore/export paths.
        get_filename_component(
            _VLLM_ASCEND_DEFAULT_BUILD_CACHE_DIR
            "${CMAKE_SOURCE_DIR}/build_cache"
            ABSOLUTE
        )
        set(
            VLLM_ASCEND_BUILD_CACHE_DIR
            "${_VLLM_ASCEND_DEFAULT_BUILD_CACHE_DIR}"
            CACHE PATH
            "vLLM-Ascend local build cache directory"
        )
    endif()
endif()

set(
    VLLM_ASCEND_BUILD_CACHE_SCRIPT
    "${CMAKE_SOURCE_DIR}/scripts/build_cache.py"
    CACHE FILEPATH
    "vLLM-Ascend local build cache helper"
)

# Correctness-sensitive adapter boundary. Callers must classify every
# compiler-visible input as prepared input, recipe, or compiler environment.
# NORMALIZE_PATH is safe only when the referenced semantic content is covered
# independently. Update these identity arguments whenever the build command or
# its inputs change; an omitted input can produce a false cache HIT. OUTPUT_DIR,
# PUBLISH_DIR, PUBLISH_STATE_DIR, and ARTIFACT_INCLUDE define artifact ownership;
# custom actions must keep private output and serialized shared publication.
function(vllm_ascend_build_cache_command OUT_VAR)
    set(required_args DOMAIN UNIT OUTPUT_DIR ENVIRONMENT_PROFILE)
    set(optional_args PUBLISH_DIR PUBLISH_STATE_DIR SOC OPERATOR ACTION OPERATOR_SOURCE REPO_ROOT)
    set(
        repeated_args
        PREPARED_INPUT
        RECIPE_FILE
        RECIPE_VALUE
        ENVIRONMENT_FILE
        ENVIRONMENT_VALUE
        ENVIRONMENT_TOOL
        NORMALIZE_PATH
        ARTIFACT_INCLUDE
        EXCLUDE
        SET_ENV
    )
    cmake_parse_arguments(
        CACHE ""
        "${required_args};${optional_args}"
        "${repeated_args};COMMAND"
        ${ARGN}
    )

    foreach(required_arg IN LISTS required_args)
        if(NOT CACHE_${required_arg})
            message(FATAL_ERROR "vllm_ascend_build_cache_command requires ${required_arg}")
        endif()
    endforeach()

    if(NOT CACHE_COMMAND)
        message(FATAL_ERROR "vllm_ascend_build_cache_command requires COMMAND")
    endif()

    if(CACHE_DOMAIN STREQUAL "custom_operator")
        if(NOT CACHE_OPERATOR_SOURCE)
            message(
                FATAL_ERROR
                "custom_operator cache requires OPERATOR_SOURCE"
            )
        endif()
        if(NOT CACHE_PUBLISH_DIR OR NOT CACHE_PUBLISH_STATE_DIR)
            message(
                FATAL_ERROR
                "custom_operator cache requires PUBLISH_DIR and PUBLISH_STATE_DIR"
            )
        endif()
    endif()

    if(NOT EXISTS "${VLLM_ASCEND_BUILD_CACHE_SCRIPT}")
        message(
            FATAL_ERROR
            "Build cache helper does not exist: ${VLLM_ASCEND_BUILD_CACHE_SCRIPT}"
        )
    endif()

    set(
        _cache_command
        "${HI_PYTHON}"
        "${VLLM_ASCEND_BUILD_CACHE_SCRIPT}"
        run
        --cache-root
        "${VLLM_ASCEND_BUILD_CACHE_DIR}"
    )

    if(CACHE_DOMAIN STREQUAL "custom_operator" AND NOT CACHE_REPO_ROOT)
        set(CACHE_REPO_ROOT "${CMAKE_SOURCE_DIR}")
    endif()
    list(INSERT CACHE_NORMALIZE_PATH 0 "${CMAKE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}")

    # Optional scalars follow CMake truth rules. Repeated values must also forward OFF and 0.
    foreach(arg IN LISTS required_args optional_args)
        if(CACHE_${arg})
            string(TOLOWER "${arg}" flag)
            string(REPLACE "_" "-" flag "${flag}")
            list(APPEND _cache_command "--${flag}" "${CACHE_${arg}}")
        endif()
    endforeach()

    foreach(arg IN LISTS repeated_args)
        string(TOLOWER "${arg}" flag)
        string(REPLACE "_" "-" flag "${flag}")
        foreach(value IN LISTS CACHE_${arg})
            list(APPEND _cache_command "--${flag}" "${value}")
        endforeach()
    endforeach()

    list(APPEND _cache_command -- ${CACHE_COMMAND})
    set(${OUT_VAR} ${_cache_command} PARENT_SCOPE)
endfunction()
