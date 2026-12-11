// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "mla_prolog_qc_qr_split_serial_tiling.h"

#include <limits>

#include "err/ops_err.h"
#include "log/log.h"
#include "../op_kernel/mla_prolog_qc_qr_split_serial_const.h"
#include "../op_kernel/mla_prolog_qc_qr_split_serial_tiling_key.h"

using namespace MlaPrologQcQrSplitSerial;

namespace optiling {
namespace {
constexpr uint32_t SMALL_TOKEN_COUNT = 16;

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
    auto compileInfo = reinterpret_cast<const MlaPrologQcQrSplitSerialCompileInfo *>(context->GetCompileInfo());
    if (compileInfo == nullptr) {
        return false;
    }
    aivNum = compileInfo->aivNum;
    ubSize = compileInfo->ubSize;
    return aivNum > 0 && ubSize > 0;
}

bool CheckRopeInputs(const gert::TilingContext *context, uint64_t totalTokens, int64_t dimRope, uint32_t &doRope)
{
    const auto *sin = context->GetOptionalInputShape(INPUT_ROPE_SIN);
    const auto *cos = context->GetOptionalInputShape(INPUT_ROPE_COS);
    const bool hasSin = sin != nullptr && sin->GetOriginShape().GetShapeSize() != 0;
    const bool hasCos = cos != nullptr && cos->GetOriginShape().GetShapeSize() != 0;
    if (hasSin != hasCos) {
        return false;
    }
    if (!hasSin) {
        doRope = 0;
        return true;
    }
    const auto *sinDesc = context->GetOptionalInputDesc(INPUT_ROPE_SIN);
    const auto *cosDesc = context->GetOptionalInputDesc(INPUT_ROPE_COS);
    if (sinDesc == nullptr || cosDesc == nullptr ||
        sinDesc->GetDataType() != ge::DT_BF16 || cosDesc->GetDataType() != ge::DT_BF16) {
        return false;
    }
    const auto &sinShape = sin->GetOriginShape();
    const auto &cosShape = cos->GetOriginShape();
    if (dimRope <= 0 || dimRope % BF16_PER_BLOCK != 0 ||
        (dimRope > FAST_ROPE_DIM && dimRope % FAST_ROPE_DIM != 0) ||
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

bool CheckDequantInputs(const gert::TilingContext *context, uint64_t totalTokens, uint64_t rowWidth)
{
    const auto *dqw = context->GetOptionalInputShape(INPUT_DEQUANT_SCALE_W);
    const auto *dqx = context->GetOptionalInputShape(INPUT_DEQUANT_SCALE_X);
    const auto *dqwDesc = context->GetOptionalInputDesc(INPUT_DEQUANT_SCALE_W);
    const auto *dqxDesc = context->GetOptionalInputDesc(INPUT_DEQUANT_SCALE_X);
    if (dqw == nullptr || dqx == nullptr || dqwDesc == nullptr || dqxDesc == nullptr) {
        return false;
    }
    if (dqwDesc->GetDataType() != ge::DT_FLOAT || dqxDesc->GetDataType() != ge::DT_FLOAT) {
        return false;
    }
    return static_cast<uint64_t>(dqw->GetOriginShape().GetShapeSize()) == rowWidth &&
           static_cast<uint64_t>(dqx->GetOriginShape().GetShapeSize()) == totalTokens;
}
} // namespace

ge::graphStatus MlaPrologQcQrSplitSerialTilingFunc(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologQcQrSplitSerial", "null context"), return ge::GRAPH_FAILED);
    auto inputShapePtr = context->GetInputShape(INPUT_MM_UQ_QR);
    auto inputDesc = context->GetInputDesc(INPUT_MM_UQ_QR);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(inputShapePtr == nullptr || inputDesc == nullptr || attrs == nullptr,
                OP_LOGE("MlaPrologQcQrSplitSerial", "null input or attrs"), return ge::GRAPH_FAILED);
    const auto numHeadsAttr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_HEADS);
    const auto dimHeadAttr = attrs->GetAttrPointer<int64_t>(ATTR_DIM_HEAD);
    const auto dimRopeAttr = attrs->GetAttrPointer<int64_t>(ATTR_DIM_ROPE);
    const auto tokenGroupAttr = attrs->GetAttrPointer<int64_t>(ATTR_TOKEN_GROUP);
    OP_CHECK_IF(numHeadsAttr == nullptr || dimHeadAttr == nullptr || dimRopeAttr == nullptr,
                OP_LOGE("MlaPrologQcQrSplitSerial", "missing dimensions"), return ge::GRAPH_FAILED);
    const int64_t numHeads = *numHeadsAttr;
    const int64_t dimHead = *dimHeadAttr;
    const int64_t dimRope = *dimRopeAttr;
    OP_CHECK_IF(numHeads <= 0 || numHeads > MAX_NUM_HEADS || dimHead <= 0 || dimHead > MAX_DIM_HEAD ||
                    dimRope < 0 || dimRope > MAX_DIM_ROPE,
                OP_LOGE("MlaPrologQcQrSplitSerial", "unsupported head dimensions"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dimHead % BF16_PER_BLOCK != 0 || dimRope % BF16_PER_BLOCK != 0,
                OP_LOGE("MlaPrologQcQrSplitSerial", "head dimensions must be 32B aligned"),
                return ge::GRAPH_FAILED);
    const auto &shape = inputShapePtr->GetOriginShape();
    const uint64_t headWidth = static_cast<uint64_t>(dimHead + dimRope);
    const uint64_t rowWidth = static_cast<uint64_t>(numHeads) * headWidth;
    OP_CHECK_IF(shape.GetDimNum() < 2 || static_cast<uint64_t>(shape.GetDim(shape.GetDimNum() - 1)) != rowWidth,
                OP_LOGE("MlaPrologQcQrSplitSerial", "packed last dimension mismatch"), return ge::GRAPH_FAILED);
    uint64_t totalTokens64 = 1;
    for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0 || (dim != 0 && totalTokens64 > std::numeric_limits<uint32_t>::max() /
                                static_cast<uint64_t>(dim)),
                    OP_LOGE("MlaPrologQcQrSplitSerial", "invalid or overflowing token dimension"),
                    return ge::GRAPH_FAILED);
        totalTokens64 *= static_cast<uint64_t>(dim);
    }
    OP_CHECK_IF(totalTokens64 > std::numeric_limits<uint32_t>::max(),
                OP_LOGE("MlaPrologQcQrSplitSerial", "token count overflow"), return ge::GRAPH_FAILED);
    uint32_t aivNum = 0;
    uint64_t ubSize = 0;
    OP_CHECK_IF(!GetPlatformInfo(context, aivNum, ubSize),
                OP_LOGE("MlaPrologQcQrSplitSerial", "failed to query platform"), return ge::GRAPH_FAILED);

    const uint32_t totalTokens = static_cast<uint32_t>(totalTokens64);
    const uint32_t numHeadsU32 = static_cast<uint32_t>(numHeads);
    const bool doDequant = (inputDesc->GetDataType() == ge::DT_INT32);
    uint32_t doRope = 0;
    OP_CHECK_IF(!CheckRopeInputs(context, totalTokens64, dimRope, doRope),
                OP_LOGE("MlaPrologQcQrSplitSerial", "invalid RoPE sin/cos inputs"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(doDequant && doRope != 0,
                OP_LOGE("MlaPrologQcQrSplitSerial", "int32 dequant path does not support RoPE inputs"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(doDequant && !CheckDequantInputs(context, totalTokens64, rowWidth),
                OP_LOGE("MlaPrologQcQrSplitSerial", "int32 dequant requires fp32 dequant_scale_w and dequant_scale_x"),
                return ge::GRAPH_FAILED);

    MlaPrologQcQrSplitSerialTilingData td;
    td.set_totalTokens(totalTokens);
    td.set_numHeads(numHeadsU32);
    td.set_dimHead(static_cast<uint32_t>(dimHead));
    td.set_dimRope(static_cast<uint32_t>(dimRope));
    td.set_doRope(doRope);
    td.set_doDequant(doDequant ? 1u : 0u);

    uint64_t tilingKey = MLA_QCQR_SERIAL_TK_BF16_DIRECT;
    uint32_t totalTasks = 0;
    if (doDequant) {
        tilingKey = MLA_QCQR_SERIAL_TK_INT32_DEQUANT_DIRECT;
        OP_CHECK_IF(ubSize <= HOST_RESERVED_UB + SCALE_X_QUEUE_RESERVE,
                    OP_LOGE("MlaPrologQcQrSplitSerial", "insufficient UB"), return ge::GRAPH_FAILED);
        const uint64_t ubAvail = ubSize - HOST_RESERVED_UB - SCALE_X_QUEUE_RESERVE;
        const uint32_t candidates[] = {24u, 16u, 12u, 8u, 6u, 4u, 2u, 1u};
        uint32_t headChunk = 0;
        uint64_t maxTokenGroup = 0;
        uint64_t bestWork = std::numeric_limits<uint64_t>::max();
        bool bestDivisible = false;
        for (uint32_t cand : candidates) {
            const uint32_t hc = cand < numHeadsU32 ? cand : numHeadsU32;
            const uint64_t chunkElems = static_cast<uint64_t>(hc) * headWidth;
            const uint64_t fixedUb = DOUBLE_BUFFER_NUM * chunkElems * sizeof(float);
            const uint64_t perRowUb = chunkElems * (DOUBLE_BUFFER_NUM * sizeof(int32_t) +
                                                    DEQUANT_OUT_BUFFER_NUM * sizeof(uint16_t));
            if (fixedUb + perRowUb > ubAvail) {
                continue;
            }
            const uint64_t maxTg = (ubAvail - fixedUb) / perRowUb;
            const uint32_t nhc = CeilDiv(numHeadsU32, hc);
            const bool divisible = (numHeadsU32 % hc) == 0u;
            if (totalTokens >= aivNum) {
                if (headChunk == 0 || (!bestDivisible && divisible && hc >= PREFERRED_HEAD_DIVISOR)) {
                    headChunk = hc;
                    maxTokenGroup = maxTg;
                    bestDivisible = divisible;
                }
                if (bestDivisible) {
                    break;
                }
                continue;
            }
            if (headChunk != 0 && hc < MIN_SMALL_T_HEAD_CHUNK) {
                break;
            }
            const uint64_t tasksPerCore = CeilDiv(totalTokens * nhc, aivNum);
            const uint64_t maxWork = tasksPerCore * static_cast<uint64_t>(hc);
            const bool strictlyBetter = (maxWork < bestWork);
            const bool betterTie = (maxWork == bestWork) && !bestDivisible && divisible && (headChunk != numHeadsU32);
            if (headChunk == 0 || strictlyBetter || betterTie) {
                headChunk = hc;
                maxTokenGroup = maxTg;
                bestWork = maxWork;
                bestDivisible = divisible;
            }
        }
        OP_CHECK_IF(headChunk == 0 || maxTokenGroup == 0,
                    OP_LOGE("MlaPrologQcQrSplitSerial", "insufficient UB for int32 dequant"), return ge::GRAPH_FAILED);
        if (maxTokenGroup > MAX_DEQUANT_TOKEN_GROUP) {
            maxTokenGroup = MAX_DEQUANT_TOKEN_GROUP;
        }
        const uint32_t numHeadChunks = CeilDiv(numHeadsU32, headChunk);
        const uint32_t desiredPerChunkTasks = CeilDiv(aivNum, numHeadChunks);
        uint32_t desiredTg = totalTokens > desiredPerChunkTasks ? CeilDiv(totalTokens, desiredPerChunkTasks) : 1u;
        if (desiredTg > maxTokenGroup) {
            desiredTg = static_cast<uint32_t>(maxTokenGroup);
        }
        OP_CHECK_IF(tokenGroupAttr != nullptr && *tokenGroupAttr < 0,
                    OP_LOGE("MlaPrologQcQrSplitSerial", "invalid token_group"), return ge::GRAPH_FAILED);
        uint32_t tokenGroup = (tokenGroupAttr == nullptr || *tokenGroupAttr == 0) ? desiredTg :
                              static_cast<uint32_t>(*tokenGroupAttr);
        tokenGroup = tokenGroup == 0 ? 1u : tokenGroup;
        OP_CHECK_IF(tokenGroup > maxTokenGroup,
                    OP_LOGE("MlaPrologQcQrSplitSerial", "token_group exceeds UB capacity"), return ge::GRAPH_FAILED);
        if (totalTokens != 0 && tokenGroup > totalTokens) {
            tokenGroup = totalTokens;
        }
        const uint32_t tokenTasks = CeilDiv(totalTokens, tokenGroup);
        totalTasks = tokenTasks * numHeadChunks;
        td.set_headChunk(headChunk);
        td.set_numHeadChunks(numHeadChunks);
        td.set_tokenGroup(tokenGroup);
        td.set_tokenTasks(tokenTasks);
        td.set_totalTasks(totalTasks);
    } else {
        tilingKey = doRope != 0 ? MLA_QCQR_SERIAL_TK_BF16_ROPE : MLA_QCQR_SERIAL_TK_BF16_DIRECT;
        const uint64_t ropeScratchBytes = doRope != 0 ?
            (ROPE_TRIG_BUFFER_COUNT + ROPE_WORK_BUFFERS_PER_HEAD * ROPE_HEAD_CHUNK) *
                static_cast<uint64_t>(dimRope) * sizeof(float) : 0ULL;
        const uint64_t reservedUb = HOST_RESERVED_UB + ropeScratchBytes;
        const uint64_t bytesPerRow =
            doRope != 0 ? (4ULL * static_cast<uint64_t>(numHeads) * static_cast<uint64_t>(dimHead + 2 * dimRope) +
                           8ULL * static_cast<uint64_t>(dimRope))
                        : (4ULL * static_cast<uint64_t>(numHeads) * static_cast<uint64_t>(dimHead + dimRope));
        OP_CHECK_IF(ubSize <= reservedUb, OP_LOGE("MlaPrologQcQrSplitSerial", "insufficient UB"),
                    return ge::GRAPH_FAILED);
        const uint64_t maxTokenGroup = (ubSize - reservedUb) / bytesPerRow;
        OP_CHECK_IF(maxTokenGroup == 0, OP_LOGE("MlaPrologQcQrSplitSerial", "insufficient UB"),
                    return ge::GRAPH_FAILED);
        const uint32_t desiredTokenGroup =
            totalTokens > SMALL_TOKEN_COUNT ? static_cast<uint32_t>(maxTokenGroup) : 1;
        OP_CHECK_IF(tokenGroupAttr != nullptr && *tokenGroupAttr < 0,
                    OP_LOGE("MlaPrologQcQrSplitSerial", "invalid token_group"), return ge::GRAPH_FAILED);
        uint32_t tokenGroup = (tokenGroupAttr == nullptr || *tokenGroupAttr == 0) ? desiredTokenGroup :
                              static_cast<uint32_t>(*tokenGroupAttr);
        tokenGroup = tokenGroup == 0 ? 1 : tokenGroup;
        OP_CHECK_IF(tokenGroup > maxTokenGroup,
                    OP_LOGE("MlaPrologQcQrSplitSerial", "token_group exceeds UB capacity: %u > %llu",
                            tokenGroup, static_cast<unsigned long long>(maxTokenGroup)), return ge::GRAPH_FAILED);
        if (totalTokens != 0 && tokenGroup > totalTokens) {
            tokenGroup = totalTokens;
        }
        const uint32_t tokenTasks = CeilDiv(totalTokens, tokenGroup);
        totalTasks = tokenTasks;
        td.set_headChunk(numHeadsU32);
        td.set_numHeadChunks(1u);
        td.set_tokenGroup(tokenGroup);
        td.set_tokenTasks(tokenTasks);
        td.set_totalTasks(totalTasks);
    }

    auto raw = context->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < td.GetDataSize(),
                OP_LOGE("MlaPrologQcQrSplitSerial", "invalid raw tiling buffer"), return ge::GRAPH_FAILED);
    td.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(td.GetDataSize());
    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE("MlaPrologQcQrSplitSerial", "null workspace sizes"),
                return ge::GRAPH_FAILED);
    workspaces[0] = 0;
    context->SetBlockDim(totalTasks == 0 ? 1 : (totalTasks < aivNum ? totalTasks : aivNum));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForMlaPrologQcQrSplitSerial(gert::TilingParseContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MlaPrologQcQrSplitSerial", "null parse context"),
                return ge::GRAPH_FAILED);
    auto compileInfo = context->GetCompiledInfo<MlaPrologQcQrSplitSerialCompileInfo>();
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(compileInfo == nullptr || platformInfo == nullptr,
                OP_LOGE("MlaPrologQcQrSplitSerial", "missing compile or platform info"), return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->aivNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return compileInfo->aivNum > 0 && compileInfo->ubSize > 0 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

IMPL_OP_OPTILING(MlaPrologQcQrSplitSerial)
    .Tiling(MlaPrologQcQrSplitSerialTilingFunc)
    .TilingParse<MlaPrologQcQrSplitSerialCompileInfo>(TilingPrepareForMlaPrologQcQrSplitSerial);
} // namespace optiling
