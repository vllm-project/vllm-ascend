// SPDX-License-Identifier: Apache-2.0
/*!
 * \file ln_matmul_tiling.cpp
 * \brief LNMatmul tiling
 *
 * y = LayerNorm(x; gamma, beta) @ weight^T (+ bias), [M, N]。
 * 向量侧 (AIV) 批量算 LN 写入用户 workspace [M, K] (xType),
 * cube 侧做 matmul (A = LN 输出, 累加 fp32, cube 内加 fp32 bias)。
 *
 * matmul 切分: 生产 shape 查表取实测最优 FixSplit + singleCoreM/N, 其余交给
 * MultiCoreMatmulTiling 自动切分(不调用 SetFixSplit/SetSingleShape)。
 */

#include <climits>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "ln_matmul_tiling.h"

using namespace matmul_tiling;

namespace optiling {

namespace {
constexpr size_t IN_X = 0;
constexpr size_t IN_WEIGHT = 1;
constexpr size_t IN_BIAS = 2;
constexpr size_t IN_GAMMA = 3;
constexpr size_t IN_BETA = 4;
constexpr size_t ATTR_TRANSPOSE_WEIGHT = 0;

// 生产 shape 实测最优 singleCoreM/singleCoreN 查表; 未命中用默认 FixSplit + 自动切分
struct ShapeSingleTiling {
    int64_t m;
    int64_t k;
    int64_t n;
    int32_t fixM;
    int32_t fixN;
    int32_t fixK;
    int32_t singleM;
    int32_t singleN;
    int32_t chunks;
};
constexpr ShapeSingleTiling kShapeSingleTiling[] = {
    {750, 1280, 1280, 128, 256, 128, 128, 320, 1},
    {750, 1280, 5120, 128, 256, 128, 128, 1280, 1},
    {750, 2560, 3584, 128, 256, 128, 128, 896, 1},
    {1499, 1280, 1280, 128, 256, 128, 128, 640, 1},
    {1499, 1280, 5120, 128, 256, 128, 128, 2560, 1},
    {1499, 2560, 3584, 128, 256, 128, 128, 1792, 1},
    {2250, 1280, 1280, 128, 128, 64, 563, 128, 1},
    {2250, 1280, 5120, 128, 256, 128, 384, 1280, 1},
    {2250, 2560, 3584, 128, 256, 128, 375, 896, 1},
    {3000, 1280, 1280, 128, 256, 128, 128, 1280, 1},
    {3000, 1280, 5120, 128, 256, 128, 128, 2560, 1},
    {3000, 2560, 3584, 128, 256, 128, 256, 1792, 1},
    {3750, 1280, 1280, 128, 128, 64, 938, 128, 1},
    {3750, 1280, 5120, 128, 256, 128, 128, 1280, 5},
    {3750, 2560, 3584, 128, 256, 128, 128, 896, 5},
    {5250, 1280, 1280, 128, 128, 64, 1313, 128, 1},
    {5250, 1280, 5120, 128, 256, 128, 880, 1280, 1},
    {5250, 2560, 3584, 128, 256, 128, 880, 448, 2},
    {6750, 1280, 1280, 128, 128, 64, 1688, 128, 1},
    {6750, 1280, 5120, 128, 256, 128, 128, 1280, 9},
    {6750, 2560, 3584, 128, 256, 128, 128, 896, 9},
};

const ShapeSingleTiling* FindShapeSingleTiling(int64_t m, int64_t k, int64_t n)
{
    for (const auto& e : kShapeSingleTiling) {
        if (e.m == m && e.k == k && e.n == n) {
            return &e;
        }
    }
    return nullptr;
}
}  // namespace

static ge::DataType GetGeDtype(gert::TilingContext* context, size_t idx)
{
    auto desc = context->GetInputDesc(idx);
    return (desc == nullptr) ? ge::DT_UNDEFINED : desc->GetDataType();
}

static DataType ToMmDataType(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT16: return DataType::DT_FLOAT16;
        case ge::DT_BF16:    return DataType::DT_BF16;
        case ge::DT_FLOAT:   return DataType::DT_FLOAT;
        default:             return DataType::DT_FLOAT16;
    }
}

// tiling 中间参数: 由 ParseTilingParams 解析填充, 供后续 matmul tiling 与字段写回使用。
struct LnmTilingParams {
    int64_t coreNum = 0;
    uint64_t ubSize = 0;
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    bool hasBias = false;
    bool transposeWeight = false;
    ge::DataType xDtype = ge::DT_BF16;
};

// 解析 shape / attr / dtype 并做合法性校验。
static ge::graphStatus ParseTilingParams(
    gert::TilingContext* context, platform_ascendc::PlatformAscendC& platform, LnmTilingParams& p)
{
    p.coreNum = platform.GetCoreNumAic();
    OP_CHECK_IF(p.coreNum == 0, OP_LOGE(context, "aic core num is 0"), return ge::GRAPH_FAILED);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, p.ubSize);

    auto xShape = context->GetInputShape(IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto wShape = context->GetInputShape(IN_WEIGHT);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    const auto attrs = context->GetAttrs();
    const bool* transWPtr = (attrs == nullptr) ? nullptr : attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_WEIGHT);
    p.transposeWeight = (transWPtr == nullptr) ? false : *transWPtr;

    const auto& xS = xShape->GetStorageShape();
    const auto& wS = wShape->GetStorageShape();
    const size_t xDim = xS.GetDimNum();
    const size_t wDim = wS.GetDimNum();
    OP_CHECK_IF(xDim < 2 || wDim != 2,
        OP_LOGE(context, "LNMatmul: tiling expects x rank >= 2 and weight rank == 2, got x=%zu w=%zu",
                xDim, wDim),
        return ge::GRAPH_FAILED);

    p.k = xS.GetDim(xDim - 1);
    p.m = 1;
    for (size_t i = 0; i + 1 < xDim; i++) {
        p.m *= xS.GetDim(i);
    }
    p.n = p.transposeWeight ? wS.GetDim(0) : wS.GetDim(1);
    int64_t wK = p.transposeWeight ? wS.GetDim(1) : wS.GetDim(0);
    OP_CHECK_IF(wK != p.k,
        OP_LOGE(context, "LNMatmul: K mismatch x.K=%ld weight.K=%ld", p.k, wK),
        return ge::GRAPH_FAILED);
    // kernel 侧 LN 归约要求 K 为 64 的倍数且 >= 128 (64 lane 折叠)
    OP_CHECK_IF((p.k & 63) != 0 || p.k < 128,
        OP_LOGE(context, "LNMatmul: K=%ld must be a multiple of 64 and >= 128", p.k),
        return ge::GRAPH_FAILED);

    // matmul tiling 的 SetShape/SetOrgShape/SetDim 接口取 int32, m/n/k/coreNum 超过 INT32_MAX
    // 会被静默截断导致维度错误; 这里显式拦截(极端大 shape 才会触发)。
    OP_CHECK_IF(p.m > INT32_MAX || p.n > INT32_MAX || p.k > INT32_MAX || p.coreNum > INT32_MAX,
        OP_LOGE(context, "LNMatmul: m/n/k/coreNum [%ld/%ld/%ld/%ld] exceed INT32_MAX, unsupported",
                p.m, p.n, p.k, p.coreNum),
        return ge::GRAPH_FAILED);

    auto biasShape = context->GetOptionalInputShape(IN_BIAS);
    p.hasBias = (biasShape != nullptr);
    if (p.hasBias) {
        const auto& bS = biasShape->GetStorageShape();
        OP_CHECK_IF(bS.GetDimNum() != 1 || bS.GetDim(0) != p.n,
            OP_LOGE(context, "LNMatmul: bias must be 1-D of length N=%ld, got rank=%zu dim0=%ld",
                    p.n, bS.GetDimNum(), (bS.GetDimNum() > 0 ? bS.GetDim(0) : -1)),
            return ge::GRAPH_FAILED);
    }
    p.xDtype = GetGeDtype(context, IN_X);
    return ge::GRAPH_SUCCESS;
}

// cube matmul tiling: A=LN 输出 [M,K] (xType), B=weight (xType, 可转置), C=y (xType, L0C fp32 累加)。
static ge::graphStatus RunMatmulTiling(
    gert::TilingContext* context, platform_ascendc::PlatformAscendC& platform, const LnmTilingParams& p,
    LNMatmulTilingData* tiling)
{
    MultiCoreMatmulTiling mmTiling(platform);
    // 混合核分离模式(taskRation=2): SetDim 取 AIV 逻辑核数 = 2 * AIC 核数
    mmTiling.SetDim(static_cast<int32_t>(p.coreNum * 2));
    mmTiling.SetAType(TPosition::GM, CubeFormat::ND, ToMmDataType(p.xDtype), false);
    mmTiling.SetBType(TPosition::GM, CubeFormat::ND, ToMmDataType(p.xDtype), p.transposeWeight);
    mmTiling.SetCType(TPosition::GM, CubeFormat::ND, ToMmDataType(p.xDtype));  // L0C 累加为 fp32, 写出 xType
    if (p.hasBias) {
        mmTiling.SetBiasType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    }
    mmTiling.SetShape(static_cast<int32_t>(p.m), static_cast<int32_t>(p.n), static_cast<int32_t>(p.k));
    mmTiling.SetOrgShape(static_cast<int32_t>(p.m), static_cast<int32_t>(p.n), static_cast<int32_t>(p.k));
    mmTiling.SetBias(p.hasBias);
    mmTiling.SetBufferSpace(-1, -1, -1);
    const ShapeSingleTiling* st = FindShapeSingleTiling(p.m, p.k, p.n);
    if (st != nullptr) {
        mmTiling.SetFixSplit(st->fixM, st->fixN, st->fixK);
        mmTiling.SetSingleShape(st->singleM, st->singleN, -1);
    }
    // 未命中查表时不要调用 SetFixSplit: 只设 FixSplit 而不设 SetSingleShape 时,
    // MultiCoreMatmulTiling 的自动切分会失败(日志 "ml0/nl0/kl0 is zero", GetTiling 返回 -1),
    // 因此表外 shape 完全交给 API 自动推导 FixSplit 与 singleCore shape。
    int64_t ret = mmTiling.GetTiling(tiling->mmTiling);
    OP_CHECK_IF(ret == -1,
        OP_LOGE(context, "LNMatmul: matmul GetTiling failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 计算块数/使用核数并写回 TilingData 各字段、设置 BlockDim 与 TilingKey。
static void FillTilingData(gert::TilingContext* context, const LnmTilingParams& p, LNMatmulTilingData* tiling)
{
    // M 方向 chunk 数(LN/MM 流水线): 表内 per-shape 配置, 默认 1(整块串行)
    int64_t chunks = 1;
    if (const ShapeSingleTiling* st = FindShapeSingleTiling(p.m, p.k, p.n)) {
        chunks = st->chunks;
    }
    if (chunks < 1) {
        chunks = 1;
    }
    if (chunks > p.m) {
        chunks = p.m;
    }
    const int64_t chunkRows = (p.m + chunks - 1) / chunks;
    tiling->set_hasBias(p.hasBias ? 1U : 0U);
    tiling->set_chunks(static_cast<uint32_t>(chunks));
    tiling->set_chunkRows(static_cast<uint32_t>(chunkRows));
    tiling->set_invK(1.0f / static_cast<float>(p.k));

    context->SetBlockDim(static_cast<uint32_t>(p.coreNum));

    // transpose_weight 经 TilingKey 传递(0=非转置, 1=转置), kernel 侧作编译期模板参数
    context->SetTilingKey(p.transposeWeight ? 1U : 0U);
}

static ge::graphStatus LNMatmulTilingFunc(gert::TilingContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    LnmTilingParams params;
    OP_CHECK_IF(ParseTilingParams(context, ascendcPlatform, params) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "LNMatmul: parse tiling params failed"), return ge::GRAPH_FAILED);

    // 勿对 TilingData(TilingDef 子类, 非 POD) 做 memset: 会清零内部指针/vtable, 后续
    // set_xxx()/SaveToBuffer() 解引用空指针导致段错误。字段由构造函数零初始化。
    LNMatmulTilingData tilingObj;
    LNMatmulTilingData* tiling = &tilingObj;
    OP_CHECK_IF(RunMatmulTiling(context, ascendcPlatform, params, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "LNMatmul: matmul tiling failed"), return ge::GRAPH_FAILED);

    FillTilingData(context, params, tiling);

    // workspace = 系统 lib workspace + [M,K] xType 的 LN 中间结果(cube 侧 A 操作数)
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    int64_t xTypeSize = (params.xDtype == ge::DT_FLOAT) ? 4 : 2;
    ws[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()) +
            static_cast<size_t>(params.m) * static_cast<size_t>(params.k) * static_cast<size_t>(xTypeSize);

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    tiling->SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling->GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForLNMatmul(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<LNMatmulCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LNMatmul)
    .Tiling(LNMatmulTilingFunc)
    .TilingParse<LNMatmulCompileInfo>(TilingPrepareForLNMatmul);

}  // namespace optiling
