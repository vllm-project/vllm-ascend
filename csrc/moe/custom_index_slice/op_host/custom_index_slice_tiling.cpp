#include "custom_index_slice_tiling.h"
#include <algorithm>
#include <limits>
#include "register/op_impl_registry.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c) {
    auto* attrs = c->GetAttrs();
    if (!attrs || !c->GetInputShape(0) || !c->GetInputDesc(0) || !c->GetOutputShape(0)) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 4; ++i) if (!attrs->GetInt(i)) return ge::GRAPH_FAILED;
    const int64_t rows = *attrs->GetInt(0), cols = *attrs->GetInt(1);
    const int64_t stride = *attrs->GetInt(2), offset = *attrs->GetInt(3);
    const auto& shape = c->GetInputShape(0)->GetStorageShape();
    const auto& out = c->GetOutputShape(0)->GetStorageShape();
    if (shape.GetDimNum() != 1 || (c->GetInputDesc(0)->GetDataType() != ge::DT_INT64 && c->GetInputDesc(0)->GetDataType() != ge::DT_INT32) ||
        rows < 0 || cols < 0 || stride < 0 || offset < 0 || out.GetDimNum() != 2 ||
        out.GetDim(0) != rows || out.GetDim(1) != cols) return ge::GRAPH_FAILED;
    const int64_t capacity = shape.GetShapeSize();
    if (capacity < 0 || offset > capacity) return ge::GRAPH_FAILED;
    if (rows > 0 && cols > 0 && (cols > capacity - offset ||
        (rows > 1 && stride > (capacity - offset - cols) / (rows - 1)))) return ge::GRAPH_FAILED;
    if (cols > 0 && rows > std::numeric_limits<int64_t>::max() / cols) return ge::GRAPH_FAILED;
    CustomIndexSliceTilingData data;
    data.set_rows(rows); data.set_columns(cols); data.set_rowStride(stride); data.set_offset(offset);
    constexpr uint32_t TILE_ELEMENTS = 2048;
    data.set_tileLength(TILE_ELEMENTS);
    // Small index tensors: one core avoids adjacent rows sharing a cache line.
    c->SetTilingKey(0); c->SetBlockDim(1);
    auto* workspace = c->GetWorkspaceSizes(1); auto* raw = c->GetRawTilingData();
    if (!workspace || !raw) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity()); raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
struct CustomIndexSliceCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(CustomIndexSlice).Tiling(Tiling).TilingParse<CustomIndexSliceCompileInfo>(Parse);
}
