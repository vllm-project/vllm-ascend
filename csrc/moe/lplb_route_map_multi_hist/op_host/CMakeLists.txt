# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
if (BUILD_OPEN_PROJECT)
    # Load-bearing: stages moe/lplb_common next to the copied kernel sources
    # so op_kernel/*.cpp can include ../../lplb_common/op_kernel/*.h.
    set(lplb_route_map_multi_hist_depends moe/lplb_common CACHE INTERNAL "Shared LPLB device helpers")
    target_sources(op_host_aclnn PRIVATE
        lplb_route_map_multi_hist_def.cpp
    )
endif()

if(NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE lplb_route_map_multi_hist ACLNNTYPE aclnn)
endif()
