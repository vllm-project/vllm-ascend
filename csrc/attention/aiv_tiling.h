// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>

namespace optiling {
// The ACLNN attribute also identifies the runtime budget in the tiling cache.
inline int64_t getAvailableAivCores(gert::TilingContext* context, size_t limitIndex) {
    auto* platformInfo = context->GetPlatformInfo();
    const auto* attrs = context->GetAttrs();
    const auto* limit = attrs == nullptr ? nullptr : attrs->GetInt(limitIndex);
    if (platformInfo == nullptr || limit == nullptr || *limit <= 0) {
        return 0;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    return std::min<int64_t>(platform.GetCoreNumAiv(), *limit);
}
}  // namespace optiling
