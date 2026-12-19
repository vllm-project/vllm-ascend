// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/type_utils.h"

// Keep diagnostics local to the plugin. The standalone op uses an external
// opsbase formatter that is not part of the vLLM-Ascend tiling library.
namespace optiling::li_log {
inline std::string Describe(ge::DataType dtype)
{
    return ge::TypeUtils::DataTypeToSerialString(dtype);
}

inline std::string Describe(const gert::Shape& shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i != 0) {
            result += ", ";
        }
        result += std::to_string(shape.GetDim(i));
    }
    return result + "]";
}
}  // namespace optiling::li_log
