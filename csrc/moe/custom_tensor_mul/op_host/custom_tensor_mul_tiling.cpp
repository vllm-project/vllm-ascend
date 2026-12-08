#include "custom_tensor_mul_tiling.h"
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c) {
    if (!c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputShape(1) ||
        !c->GetInputDesc(0) || !c->GetInputDesc(1) || !c->GetOutputShape(0) || !c->GetOutputDesc(0))
        return ge::GRAPH_FAILED;
    const auto& x = c->GetInputShape(0)->GetStorageShape();
    const auto& y = c->GetInputShape(1)->GetStorageShape();
    const auto dtype = c->GetInputDesc(0)->GetDataType();
    if (dtype != c->GetInputDesc(1)->GetDataType() || dtype != c->GetOutputDesc(0)->GetDataType() ||
        (dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) ||
        x.GetDimNum() > 8 || x != c->GetOutputShape(0)->GetStorageShape()) return ge::GRAPH_FAILED;
    const bool broadcast = x != y;
    if (broadcast && !(x.GetDimNum() == 2 && y.GetDimNum() == 2 &&
        x.GetDim(0) == y.GetDim(0) && y.GetDim(1) == 1 && x.GetDim(1) > 0)) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < x.GetDimNum(); ++i) if (x.GetDim(i) < 0) return ge::GRAPH_FAILED;
    const int64_t total = x.GetShapeSize();
    if (total < 0) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t cores = platform.GetCoreNumAiv();
    // Three double-buffered queues plus two FP32 promotion buffers: <= 32 bytes/element.
    if (cores == 0 || ub < 32768) return ge::GRAPH_FAILED;
    const uint32_t tile = std::min<uint64_t>(4096, ((ub - 16384) / 32 / 256) * 256);
    if (tile == 0) return ge::GRAPH_FAILED;
    const int64_t width = broadcast ? x.GetDim(1) : 1;
    const int64_t tasks = broadcast ? x.GetDim(0) * ((width - 1) / tile + 1) :
        (total == 0 ? 0 : (total - 1) / tile + 1);
    CustomTensorMulTilingData data;
    data.set_totalLength(total); data.set_rowWidth(width);
    data.set_tileLength(tile); data.set_broadcastRow(broadcast);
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
struct CustomTensorMulCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(CustomTensorMul).Tiling(Tiling).TilingParse<CustomTensorMulCompileInfo>(Parse);
}
