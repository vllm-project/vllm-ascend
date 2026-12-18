# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()
add_op_to_compiled_list()
# The private variant reuses the base resolver's tiling, shape and SIMT implementation.
set(hisparse_resolve_residency_c8_depends attention/hisparse_resolve_residency CACHE INTERNAL "C8 resolver dependency")
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        hisparse_resolve_residency_c8_def.cpp
    )
endif()
add_modules_sources(
    OPTYPE hisparse_resolve_residency_c8
    ACLNNTYPE aclnn
)
add_ops_compile_options(
    OP_NAME HisparseResolveResidencyC8
    OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off
)
