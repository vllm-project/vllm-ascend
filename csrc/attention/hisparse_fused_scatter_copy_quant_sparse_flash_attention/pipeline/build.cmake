# SPDX-License-Identifier: Apache-2.0
# The Copy-SFA A5 pipeline uses the CANN C API with a dav-3510 kernel.
find_program(HISPARSE_BISHENG NAMES bisheng HINTS "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin" REQUIRED)

get_filename_component(copy_sfa_source "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(copy_sfa_pipeline_object "${CMAKE_CURRENT_BINARY_DIR}/hisparse_pipeline.o")
set(copy_sfa_pipeline_library "${CMAKE_CURRENT_BINARY_DIR}/libhisparse_pipeline.so")
file(GLOB copy_sfa_headers CONFIGURE_DEPENDS
    "${copy_sfa_source}/*.h" "${copy_sfa_source}/pipeline/*.h")

add_custom_command(
    OUTPUT "${copy_sfa_pipeline_object}"
    COMMAND "${HISPARSE_BISHENG}" -fPIC --npu-arch=dav-3510 -c -O3 -std=c++17 -x asc
            "${copy_sfa_source}/kernel.asc" -o "${copy_sfa_pipeline_object}"
    DEPENDS "${copy_sfa_source}/kernel.asc" ${copy_sfa_headers}
    VERBATIM
)
add_custom_command(
    OUTPUT "${copy_sfa_pipeline_library}"
    COMMAND "${HISPARSE_BISHENG}" -shared -fPIC --npu-arch=dav-3510
            -o "${copy_sfa_pipeline_library}" "${copy_sfa_pipeline_object}" -lm
            "-Wl,-soname,libhisparse_pipeline.so"
            "-Wl,--version-script=${copy_sfa_source}/exports.map"
    DEPENDS "${copy_sfa_pipeline_object}" "${copy_sfa_source}/exports.map"
    VERBATIM
)
add_custom_target(hisparse_copy_sfa_pipeline DEPENDS "${copy_sfa_pipeline_library}")
add_library(hisparse_copy_sfa_pipeline_library SHARED IMPORTED)
set_target_properties(hisparse_copy_sfa_pipeline_library PROPERTIES
    IMPORTED_LOCATION "${copy_sfa_pipeline_library}" IMPORTED_NO_SONAME TRUE)
add_dependencies(vllm_ascend_C hisparse_copy_sfa_pipeline)
target_link_libraries(vllm_ascend_C PRIVATE hisparse_copy_sfa_pipeline_library)
install(FILES "${copy_sfa_pipeline_library}" DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
