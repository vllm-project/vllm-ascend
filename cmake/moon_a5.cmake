# SPDX-License-Identifier: Apache-2.0
# Build the experimental benchmark kernels for a concrete Ascend 950 SKU.
# Automatic production dispatch remains restricted by hardware_profile.py.
set(MOON_HOST "${ASCEND_HOME_PATH}/${CMAKE_HOST_SYSTEM_PROCESSOR}-linux")
set(MOON_API "${MOON_HOST}/tikcpp/tikcfw")
set(MOON_BISHENG "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin/bisheng")
string(TOUPPER "${SOC_VERSION}" MOON_SOC_UPPER)
string(REGEX REPLACE "^ASCEND" "Ascend" MOON_PLATFORM_SOC "${MOON_SOC_UPPER}")
set(MOON_PLATFORM "${MOON_HOST}/data/platform_config/${MOON_PLATFORM_SOC}.ini")
if(NOT EXISTS "${MOON_PLATFORM}" OR NOT EXISTS "${MOON_BISHENG}")
  message(FATAL_ERROR "Missing ${MOON_PLATFORM} or ${MOON_BISHENG}; check SOC_VERSION and ASCEND_HOME_PATH")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MOON_PLATFORM}")
file(STRINGS "${MOON_PLATFORM}" MOON_AIV REGEX "^CCEC_AIV_version=dav-c310-vec$")
if(NOT MOON_AIV)
  message(FATAL_ERROR "Expected dav-c310-vec in ${MOON_PLATFORM}")
endif()

# Direct mixed host/device compilation: each TU defines its own g_tilingKey.
set(MOON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/sampling")
set(MOON_OBJECTS "")
foreach(part IN ITEMS moon_device moon_wide)
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/${part}.o")
  add_custom_command(OUTPUT "${obj}"
    COMMAND "${MOON_BISHENG}" -xcce -O2 -std=c++17 -fPIC --cce-aicore-arch=dav-c310-vec
      "-I${MOON_HOST}/asc" "-I${ASCEND_HOME_PATH}/include"
      "-I${MOON_API}" "-I${MOON_API}/impl" "-I${MOON_API}/interface"
      "-I${ASCEND_HOME_PATH}/include/base"
      -DVLLM_ASCEND_MOON_A5 "-Dg_tilingKey=${part}_tilingKey"
      -c "${MOON_DIR}/${part}.cpp" -o "${obj}"
    DEPENDS "${MOON_DIR}/${part}.cpp" "${MOON_DIR}/moon_common.h"
            "${MOON_BISHENG}" "${MOON_PLATFORM}" "${CMAKE_CURRENT_LIST_FILE}"
    VERBATIM)
  set_source_files_properties("${obj}" PROPERTIES EXTERNAL_OBJECT TRUE)
  list(APPEND MOON_OBJECTS "${obj}")
endforeach()

target_sources(vllm_ascend_C PRIVATE csrc/sampling/small_k.cpp ${MOON_OBJECTS})
target_compile_definitions(vllm_ascend_C PRIVATE VLLM_ASCEND_MOON_DEVICE VLLM_ASCEND_MOON_A5)
target_link_libraries(vllm_ascend_C PRIVATE runtime nnopbase profapi)
target_link_options(vllm_ascend_C PRIVATE "-Wl,-rpath-link,${ASCEND_HOME_PATH}/lib64:${MOON_HOST}/devlib")
