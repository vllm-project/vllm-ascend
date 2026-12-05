#include "mla_prolog_qc_qr_split_tiling.h"

#include <limits>

#include "err/ops_err.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mla_prolog_qc_qr_split_tiling_data.h"

using namespace MlaPrologQcQrSplit;

namespace optiling {
namespace {
constexpr uint64_t HOST_RESERVED_UB = 4096;
constexpr uint64_t ROPE_HEAD_CHUNK = 8;

uint32_t CeilDiv(uint32_t x, uint32_t y)
{
    return x / y + static_cast<uint32_t>(x % y != 0);
}

bool GetPlatformInfo(const gert::TilingContext *context, uint32_t &aivNum, uint64_t &ubSize)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        aivNum = platform.GetCoreNumAiv();
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        return aivNum > 0 && ubSize > 0;
    }
    auto compileInfo = reinterpret_cast<const MlaPrologQcQrSplitCompileInfo *>(context->GetCompileInfo());
    if (compileInfo == nullptr) {
        return false;
    }
    aivNum = compileInfo->aivNum;
    ubSize = compileInfo->ubSize;
    return aivNum > 0 && ubSize > 0;
}

bool CheckRopeInputs(const gert::TilingContext *context, uint64_t totalTokens, int64_t dimRope, uint32_t &doRope)
{
    const auto *sin = context->GetOptionalInputShape(1);
    const auto *cos = context->GetOptionalInputShape(2);
    const bool hasSin = sin != nullptr && sin->GetOriginShape().GetShapeSize() != 0;
    const bool hasCos = cos != nullptr && cos->GetOriginShape().GetShapeSize() != 0;
    if (hasSin != hasCos) {
        return false;
    }
    if (!hasSin) {
        doRope = 0;
        return true;
    }
    const auto *sinDesc = context->GetOptionalInputDesc(1);
    const auto *cosDesc = context->GetOptionalInputDesc(2);
    if (sinDesc == nullptr || cosDesc == nullptr ||
        sinDesc->GetDataType() != ge::DT_BF16 || cosDesc->GetDataType() != ge::DT_BF16) {
        return false;
    }
    const auto &sinShape = sin->GetOriginShape();
    const auto &cosShape = cos->GetOriginShape();
    if (dimRope <= 0 || (dimRope % 16) != 0 || (dimRope > 64 && (dimRope % 64) != 0) ||
        sinShape.GetDimNum() < 2 || cosShape.GetDimNum() < 2 ||
        sinShape.GetDim(sinShape.GetDimNum() - 1) != dimRope ||
        cosShape.GetDim(cosShape.GetDimNum() - 1) != dimRope ||
        static_cast<uint64_t>(sinShape.GetShapeSize()) != totalTokens * static_cast<uint64_t>(dimRope) ||
        static_cast<uint64_t>(cosShape.GetShapeSize()) != totalTokens * static_cast<uint64_t>(dimRope)) {
        return false;
    }
    doRope = 1;
    return true;
}
}

ge::graphStatus MlaPrologQcQrSplitTilingFunc(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologQcQrSplit", "null context"), return ge::GRAPH_FAILED);
    auto inputShapePtr = context->GetInputShape(0);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(inputShapePtr == nullptr || attrs == nullptr,
                OP_LOGE("MlaPrologQcQrSplit", "null input or attrs"), return ge::GRAPH_FAILED);
    const auto numHeadsAttr = attrs->GetAttrPointer<int64_t>(0);
    const auto dimHeadAttr = attrs->GetAttrPointer<int64_t>(1);
    const auto dimRopeAttr = attrs->GetAttrPointer<int64_t>(2);
    const auto tokenGroupAttr = attrs->GetAttrPointer<int64_t>(3);
    OP_CHECK_IF(numHeadsAttr == nullptr || dimHeadAttr == nullptr || dimRopeAttr == nullptr,
                OP_LOGE("MlaPrologQcQrSplit", "missing dimensions"), return ge::GRAPH_FAILED);
    const int64_t numHeads = *numHeadsAttr;
    const int64_t dimHead = *dimHeadAttr;
    const int64_t dimRope = *dimRopeAttr;
    OP_CHECK_IF(numHeads <= 0 || numHeads > 128 || dimHead <= 0 || dimHead > 256 || dimRope < 0 || dimRope > 256,
                OP_LOGE("MlaPrologQcQrSplit", "unsupported head dimensions"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dimHead % 16 != 0 || dimRope % 16 != 0,
                OP_LOGE("MlaPrologQcQrSplit", "head dimensions must be 32B aligned"),
                return ge::GRAPH_FAILED);
    const auto &shape = inputShapePtr->GetOriginShape();
    OP_CHECK_IF(shape.GetDimNum() < 2 || shape.GetDim(shape.GetDimNum() - 1) != numHeads * (dimHead + dimRope),
                OP_LOGE("MlaPrologQcQrSplit", "packed last dimension mismatch"), return ge::GRAPH_FAILED);
    uint64_t totalTokens64 = 1;
    for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i) {
        OP_CHECK_IF(shape.GetDim(i) < 0, OP_LOGE("MlaPrologQcQrSplit", "negative token dimension"),
                    return ge::GRAPH_FAILED);
        totalTokens64 *= shape.GetDim(i);
    }
    OP_CHECK_IF(totalTokens64 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE("MlaPrologQcQrSplit", "token count overflow"), return ge::GRAPH_FAILED);
    uint32_t aivNum = 0;
    uint64_t ubSize = 0;
    OP_CHECK_IF(!GetPlatformInfo(context, aivNum, ubSize),
                OP_LOGE("MlaPrologQcQrSplit", "failed to query platform"), return ge::GRAPH_FAILED);

    const uint32_t totalTokens = static_cast<uint32_t>(totalTokens64);
    uint32_t doRope = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, totalTokens64, dimRope, doRope),
                OP_LOGE("MlaPrologQcQrSplit", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);

    const uint64_t ropeScratchBytes =
        doRope != 0 ? (2ULL + 3ULL * ROPE_HEAD_CHUNK) * static_cast<uint64_t>(dimRope) * sizeof(float) : 0ULL;
    const uint64_t reservedUb = HOST_RESERVED_UB + ropeScratchBytes;
    const uint64_t bytesPerRow =
        doRope != 0 ? (4ULL * static_cast<uint64_t>(numHeads) * static_cast<uint64_t>(dimHead + 2 * dimRope) +
                       8ULL * static_cast<uint64_t>(dimRope))
                    : (8ULL * static_cast<uint64_t>(numHeads) * static_cast<uint64_t>(dimHead + dimRope));
    OP_CHECK_IF(ubSize <= reservedUb, OP_LOGE("MlaPrologQcQrSplit", "insufficient UB"),
                return ge::GRAPH_FAILED);
    const uint64_t maxTokenGroup = (ubSize - reservedUb) / bytesPerRow;
    OP_CHECK_IF(maxTokenGroup == 0, OP_LOGE("MlaPrologQcQrSplit", "insufficient UB"), return ge::GRAPH_FAILED);
    const uint32_t desiredTokenGroup = totalTokens > 16 ? static_cast<uint32_t>(maxTokenGroup) : 1;
    uint32_t tokenGroup = tokenGroupAttr == nullptr || *tokenGroupAttr == 0 ? desiredTokenGroup :
                          static_cast<uint32_t>(*tokenGroupAttr);
    OP_CHECK_IF(tokenGroupAttr != nullptr && *tokenGroupAttr < 0,
                OP_LOGE("MlaPrologQcQrSplit", "invalid token_group"), return ge::GRAPH_FAILED);
    tokenGroup = tokenGroup == 0 ? 1 : tokenGroup;
    OP_CHECK_IF(tokenGroup > maxTokenGroup,
                OP_LOGE("MlaPrologQcQrSplit", "token_group exceeds UB capacity: %u > %llu",
                        tokenGroup, static_cast<unsigned long long>(maxTokenGroup)), return ge::GRAPH_FAILED);
    if (totalTokens != 0 && tokenGroup > totalTokens) {
        tokenGroup = totalTokens;
    }

    MlaPrologQcQrSplitTilingData td{};
    td.totalTokens = totalTokens;
    td.numHeads = static_cast<uint32_t>(numHeads);
    td.dimHead = static_cast<uint32_t>(dimHead);
    td.dimRope = static_cast<uint32_t>(dimRope);
    td.totalTasks = CeilDiv(totalTokens, tokenGroup);
    td.tokenGroup = tokenGroup;
    td.doRope = doRope;
    auto raw = context->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < sizeof(td),
                OP_LOGE("MlaPrologQcQrSplit", "invalid raw tiling buffer"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(raw->GetData(), raw->GetCapacity(), &td, sizeof(td)) != EOK,
                OP_LOGE("MlaPrologQcQrSplit", "failed to copy tiling"), return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(td));
    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE("MlaPrologQcQrSplit", "null workspace sizes"),
                return ge::GRAPH_FAILED);
    workspaces[0] = 0;
    context->SetBlockDim(td.totalTasks == 0 ? 1 : (td.totalTasks < aivNum ? td.totalTasks : aivNum));
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForMlaPrologQcQrSplit(gert::TilingParseContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologQcQrSplit", "null parse context"),
                return ge::GRAPH_FAILED);
    auto compileInfo = context->GetCompiledInfo<MlaPrologQcQrSplitCompileInfo>();
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(compileInfo == nullptr || platformInfo == nullptr,
                OP_LOGE("MlaPrologQcQrSplit", "missing compile or platform info"), return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->aivNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return compileInfo->aivNum > 0 && compileInfo->ubSize > 0 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

IMPL_OP_OPTILING(MlaPrologQcQrSplit)
    .Tiling(MlaPrologQcQrSplitTilingFunc)
    .TilingParse<MlaPrologQcQrSplitCompileInfo>(TilingPrepareForMlaPrologQcQrSplit);
}
