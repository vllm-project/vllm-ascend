#include "custom_sigmoid_tiling.h"
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c) {
    if (!c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputDesc(0) ||
        !c->GetOutputShape(0) || !c->GetOutputDesc(0)) return ge::GRAPH_FAILED;
    const auto& shape = c->GetInputShape(0)->GetStorageShape();
    const auto dtype = c->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) ||
        dtype != c->GetOutputDesc(0)->GetDataType() || shape.GetDimNum() > 8 ||
        shape != c->GetOutputShape(0)->GetStorageShape()) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) if (shape.GetDim(i) < 0) return ge::GRAPH_FAILED;
    const int64_t total = shape.GetShapeSize();
    if (total < 0) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    // Two double-buffered I/O queues, FP32 input/output and API scratch.
    constexpr uint32_t RESERVED_UB = 16384;
    constexpr uint32_t BYTES_PER_ELEMENT = 28;
    constexpr uint32_t MAX_TILE = 4096;
    constexpr uint32_t ALIGN_ELEMENTS = 256;
    if (cores == 0 || ub < RESERVED_UB + BYTES_PER_ELEMENT * ALIGN_ELEMENTS) return ge::GRAPH_FAILED;
    const uint32_t tile = std::min<uint64_t>(MAX_TILE,
        ((ub - RESERVED_UB) / BYTES_PER_ELEMENT / ALIGN_ELEMENTS) * ALIGN_ELEMENTS);
    const int64_t tasks = total == 0 ? 0 : (total - 1) / tile + 1;
    CustomSigmoidTilingData data;
    data.set_totalLength(total); data.set_tileLength(tile);
    c->SetTilingKey(0);
    c->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1, std::min<int64_t>(cores, tasks))));
    auto* workspace = c->GetWorkspaceSizes(1);
    auto* raw = c->GetRawTilingData();
    if (!workspace || !raw) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
struct CustomSigmoidCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(CustomSigmoid).Tiling(Tiling).TilingParse<CustomSigmoidCompileInfo>(Parse);
}
