// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>

namespace qmla_meta {
// Reserve a header and three 16-word records per Cube core for each request.
constexpr int64_t kMaxCubeCores = 64;
inline int64_t scheduleCols(int64_t requests)
{
    return std::max<int64_t>(16384, 16 + requests * 3 * kMaxCubeCores * 16);
}
}  // namespace qmla_meta
