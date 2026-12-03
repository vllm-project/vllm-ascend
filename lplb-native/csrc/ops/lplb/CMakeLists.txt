# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# LPLB direct-launch operators: ``count_idx`` and ``map_idx``.
#
# ``lplb_kernel.cpp`` is compiled by bisheng with ``-xasc --npu-arch=dav-2201``
# (see the top-level CMakeLists.txt) and contains both kernels plus the
# ``extern "C"`` launch wrappers.  ``lplb_plugin.cpp`` is compiled by g++ and
# only registers the torch operators, validates arguments and launches.
register_direct_launch_op(
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lplb_kernel.cpp"
    "op_kernel"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_plugin/lplb_plugin.cpp"
    "op_kernel"
)
