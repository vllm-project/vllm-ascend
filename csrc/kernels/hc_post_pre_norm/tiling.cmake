# The direct-launch kernel builds HcPre tiling locally. Derive its plain device
# struct from the registered schema just as the OPP build does.
set(hc_schema "${HC_PRE_DIR}/op_host/hc_pre_tiling.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${hc_schema}")
file(STRINGS "${hc_schema}" hc_fields REGEX "^[ ]*TILING_DATA_FIELD_DEF[(]")
set(hc_struct "struct HcPreTilingData {\n")
foreach(field IN LISTS hc_fields)
    string(REGEX REPLACE ".*[(]([a-z0-9_]+), *([a-zA-Z0-9_]+)[)].*" "\\1 \\2" declaration "${field}")
    string(APPEND hc_struct "    ${declaration};\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hc_pre_fields.h" CONTENT "${hc_struct}};\n")
