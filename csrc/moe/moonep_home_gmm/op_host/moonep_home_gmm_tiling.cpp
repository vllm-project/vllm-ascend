// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/home_gmm_tiling.h"

namespace optiling {
namespace {
ge::graphStatus TileBf16(gert::TilingContext* context, const RangeArgs& range)
{
    const auto* attrs = context->GetAttrs();
    const auto* transposed = attrs->GetAttrPointer<bool>(1);
    const auto* nz = attrs->GetAttrPointer<bool>(2);
    auto* data = context->GetTilingData<MoonepHomeGmmBf16Tiling>();
    if (transposed == nullptr || nz == nullptr || data == nullptr) {
        return ge::GRAPH_FAILED;
    }
    matmul_tiling::MatmulApiTiling tiler;
    using namespace matmul_tiling;
    tiler.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_BF16, false);
    tiler.SetBType(TPosition::GM, *nz ? CubeFormat::NZ : CubeFormat::ND, DataType::DT_BF16, *transposed);
    tiler.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_BF16);
    tiler.SetBias(false);
    constexpr int64_t kTileM = 128;
    constexpr int64_t kTileN = 128;
    tiler.SetOrgShape(kTileM, range.n, range.k);
    tiler.SetShape(kTileM, kTileN, range.k);
    tiler.SetFixSplit(kTileM, kTileN, -1);
    Bf16Plan plan{};
    if (tiler.GetTiling(plan.tiling) < 0) {
        return ge::GRAPH_FAILED;
    }
    plan.k = range.k;
    plan.n = range.n;
    plan.cores = range.cores;
    plan.transposed = *transposed;
    plan.nz = *nz;
    *data = {range, plan};

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* x = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    const auto* config = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* workspace = context->GetWorkspaceSizes(1);
    if (x == nullptr || config == nullptr || config->GetSize() != 6 || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const bool mxfp4 = x->GetDataType() == ge::DT_FLOAT8_E4M3FN;
    if (!mxfp4 && x->GetDataType() != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    if (mxfp4 && (context->GetOptionalInputShape(2) == nullptr || context->GetOptionalInputShape(3) == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t alignment = mxfp4 ? 128 : 16;
    const auto* values = config->GetData();
    if (values[0] <= 0 || values[1] <= 0 || values[0] % alignment != 0 || values[1] % alignment != 0 ||
        values[2] <= 0 || values[3] < 0 || values[4] <= values[3] || values[4] > values[2] ||
        values[5] <= 0 || values[2] > std::numeric_limits<uint32_t>::max() ||
        values[5] > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const RangeArgs range{static_cast<uint64_t>(values[0]), static_cast<uint64_t>(values[1]),
        static_cast<uint32_t>(values[2]), static_cast<uint32_t>(values[3]),
        static_cast<uint32_t>(values[4]), static_cast<uint32_t>(values[5])};

    if (mxfp4) {
        auto* data = context->GetTilingData<RangeArgs>();
        if (data == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *data = range;
    } else if (TileBf16(context, range) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(mxfp4 ? kHomeGmmMxfp4Key : kHomeGmmBf16Key);
    context->SetBlockDim(range.cores);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepHomeGmmCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepHomeGmm).Tiling(Tile).TilingParse<MoonepHomeGmmCompileInfo>(Parse);
}  // namespace optiling
