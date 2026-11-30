// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
struct PackedQsfaGeometry {
    uint32_t rows;
    uint32_t kvRows;
    uint32_t heads;
    uint32_t topk;
    float scale;
};

// The A5 packed TND path accepts a single synthetic sequence backed by a KV slab.
ge::graphStatus ParsePackedQsfa(const gert::TilingContext* context, PackedQsfaGeometry& geometry);
}  // namespace optiling
