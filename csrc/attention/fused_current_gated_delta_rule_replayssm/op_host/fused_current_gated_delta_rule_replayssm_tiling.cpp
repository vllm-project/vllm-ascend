/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_current_gated_delta_rule_replayssm_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "err/ops_err.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/fused_current_gated_delta_rule_replayssm_tiling_data.h"

using namespace FusedCurrentGatedDeltaRuleReplayssm;

namespace optiling {
namespace {

constexpr size_t QUERY_INDEX = 0;
constexpr size_t KEY_INDEX = 1;
constexpr size_t VALUE_INDEX = 2;
constexpr size_t BETA_INDEX = 3;
constexpr size_t STATE_INDEX = 4;
constexpr size_t D_WINDOW_INDEX = 5;
constexpr size_t K_WINDOW_INDEX = 6;
constexpr size_t DECAY_WINDOW_INDEX = 7;
constexpr size_t ACTUAL_SEQ_LENGTHS_INDEX = 8;
constexpr size_t SSM_STATE_INDICES_INDEX = 9;
constexpr size_t BUF_STATE_INDICES_INDEX = 10;
constexpr size_t PREV_ACCEPTED_INDEX = 11;
constexpr size_t PREV_BANK_INDEX = 12;
constexpr size_t G_INDEX = 13;
constexpr size_t GK_INDEX = 14;
constexpr size_t A_INDEX = 15;
constexpr size_t A_LOG_INDEX = 16;
constexpr size_t DT_BIAS_INDEX = 17;

constexpr uint32_t MAX_HEAD_NUM = 256;
constexpr uint32_t MAX_HEAD_DIM = 512;
constexpr uint32_t MAX_WINDOW_LEN = 32;
constexpr uint32_t TOKEN_CHUNK = 4;
constexpr uint32_t META_CHUNK = 32;
constexpr uint32_t BF16_PER_BLOCK = 16;
constexpr uint32_t FP32_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LEN = 64;
constexpr uint32_t DOT_ROW_CHUNK_LARGE = 64;
constexpr uint32_t DOT_ROW_CHUNK_SMALL = 32;
constexpr uint64_t UB_ALIGN_BYTES = 256;
constexpr uint64_t BLOCK_ALIGN_BYTES = 32;
constexpr uint64_t PIPE_RESERVE_BYTES = 2048;

uint32_t CeilDivU32(uint32_t x, uint32_t y)
{
    return x / y + static_cast<uint32_t>(x % y != 0);
}

uint32_t AlignU32(uint32_t x, uint32_t y)
{
    return CeilDivU32(x, y) * y;
}

uint64_t AlignU64(uint64_t x, uint64_t y)
{
    return (x / y + static_cast<uint64_t>(x % y != 0)) * y;
}

bool CheckRank(const gert::Shape &shape, size_t expected, const char *name)
{
    if (shape.GetDimNum() != expected) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "%s rank must be %zu, got %zu.", name, expected,
                shape.GetDimNum());
        return false;
    }
    return true;
}

uint32_t ComputeFusedWorkMatElems(uint32_t dk, uint32_t vStep, uint32_t dotRowChunk)
{
    const uint32_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint32_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint32_t compactK = std::min(alignK, REPEAT_LEN);
    const uint32_t dotRows = std::min(alignVStep, dotRowChunk);
    const uint32_t dotElems = 2U * dotRows * compactK + REPEAT_LEN;
    const uint32_t brcbElems = alignVStep * FP32_PER_BLOCK;
    // FAST_GDN_FUSED RunInterleavedPreprocess batches up to 24 Gram+L2Norm rows (h0+h1 = 2 * 24 * 64 = 3072 floats).
    constexpr uint32_t kFastGramMinElems = 2U * (TOKEN_CHUNK * (TOKEN_CHUNK + 2U)) * REPEAT_LEN;
    const uint32_t minFastElems = (dk == 128U) ? kFastGramMinElems : 0U;
    return std::max(std::max(dotElems, brcbElems), minFastElems);
}

uint64_t AlignPhase512(uint64_t offset, uint64_t phase256)
{
    offset = AlignU64(offset, UB_ALIGN_BYTES);
    if ((offset & 511ULL) != phase256) {
        offset += UB_ALIGN_BYTES;
    }
    return offset;
}

uint64_t ComputeFusedTmpBufBytes(uint32_t nv, uint32_t dk, uint32_t vStep, bool stateFp32, bool hasG, bool hasGk,
                                 bool useGateInKernel, bool dtBiasFp32, uint32_t decayMode, uint32_t stateBufNum,
                                 uint32_t dotRowChunk)
{
    const uint64_t alignNv = AlignU32(nv, BF16_PER_BLOCK);
    const uint64_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint64_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint64_t workMatElems = ComputeFusedWorkMatElems(dk, vStep, dotRowChunk);
    const uint64_t slots = (stateBufNum >= 2U) ? 2ULL : 1ULL;
    const bool needVecTmp = hasGk || (decayMode == FUSED_DECAY_MODE_VECTOR);
    uint64_t offset = 0;

    // 1. Metadata arrays (5 * 32 * 4 = 640 B) + optional per-head gate constants (A_log, dt_bias)
    offset = AlignU64(offset, UB_ALIGN_BYTES) + 5ULL * static_cast<uint64_t>(META_CHUNK) * sizeof(int32_t);
    if (useGateInKernel) {
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + alignNv * sizeof(float); // aLogUb_ (-exp(A_log))
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + alignNv * sizeof(float); // dtBiasUb_ (FP32)
        if (!dtBiasFp32) {
            offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + alignNv * sizeof(uint16_t); // dtBiasBf16Ub_
        }
    }

    // 2. Ping-pong state buffers (always aligned to 512B phase=0 for bank-group disjointness)
    if (stateFp32) {
        for (uint64_t p = 0; p < slots; ++p) {
            offset = AlignPhase512(offset, 0ULL) + alignVStep * alignK * sizeof(float);
        }
    } else {
        for (uint64_t p = 0; p < slots; ++p) {
            offset = AlignU64(offset, UB_ALIGN_BYTES) + alignVStep * alignK * sizeof(uint16_t);
        }
        offset = AlignPhase512(offset, 0ULL) + alignVStep * alignK * sizeof(float);
    }

    // 3. Bank-staggered workMatUb_ on 512B phase=256
    offset = AlignPhase512(offset, UB_ALIGN_BYTES) + workMatElems * sizeof(float);

    // 4. Persistent FP32 compute vectors (qUb_, kUb_, prevKUb_, [vecTmp1Ub_] on 512B phase=256)
    offset = AlignPhase512(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(float);
    offset = AlignPhase512(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(float);
    offset = AlignPhase512(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(float);
    if (needVecTmp) {
        offset = AlignPhase512(offset, UB_ALIGN_BYTES) + alignK * sizeof(float);
        offset = AlignU64(offset, UB_ALIGN_BYTES) + alignK * sizeof(float); // vecTmp0Ub_
    }
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * BF16_PER_BLOCK * sizeof(float);
    if (useGateInKernel) {
        offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * BF16_PER_BLOCK * sizeof(float); // aUb_
        offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * BF16_PER_BLOCK * sizeof(float); // gTmpUb_
    }
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignVStep * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignVStep * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignVStep * sizeof(float); // projUb_
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * FP32_PER_BLOCK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * FP32_PER_BLOCK * sizeof(float);

    // 5. Per-slot MTE2 input staging buffers
    offset = AlignU64(offset, UB_ALIGN_BYTES);
    for (uint64_t p = 0; p < slots; ++p) {
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignVStep * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(uint16_t);
        if (decayMode == FUSED_DECAY_MODE_VECTOR) {
            offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(float);
        } else if (decayMode == FUSED_DECAY_MODE_SCALAR) {
            offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + FP32_PER_BLOCK * sizeof(float);
        }
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignVStep * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * BF16_PER_BLOCK * sizeof(uint16_t);
        if (hasG) {
            offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * FP32_PER_BLOCK * sizeof(float);
        }
        if (useGateInKernel) {
            offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * BF16_PER_BLOCK * sizeof(uint16_t);
        }
        if (hasGk) {
            offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(float);
        }
    }

    // 6. Small MTE3 output staging buffers
    offset = AlignU64(offset, UB_ALIGN_BYTES);
    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignVStep * sizeof(uint16_t);
    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignVStep * sizeof(uint16_t);
    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(uint16_t);
    if (decayMode == FUSED_DECAY_MODE_VECTOR) {
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * alignK * sizeof(float);
    } else if (decayMode == FUSED_DECAY_MODE_SCALAR) {
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(TOKEN_CHUNK) * FP32_PER_BLOCK * sizeof(float);
    }
    return AlignU64(offset, UB_ALIGN_BYTES);
}

uint64_t EstimateFusedUbBytes(uint32_t nv, uint32_t dk, uint32_t vStep, bool stateFp32, bool hasG, bool hasGk,
                              bool useGateInKernel, bool dtBiasFp32, uint32_t decayMode, uint32_t stateBufNum,
                              uint32_t dotRowChunk)
{
    return ComputeFusedTmpBufBytes(nv, dk, vStep, stateFp32, hasG, hasGk, useGateInKernel, dtBiasFp32, decayMode,
                                   stateBufNum, dotRowChunk) +
           PIPE_RESERVE_BYTES;
}

uint32_t SelectFusedVStep(uint32_t b, uint32_t nv, uint32_t dk, uint32_t dv, bool stateFp32, bool hasG, bool hasGk,
                          bool useGateInKernel, bool dtBiasFp32, uint32_t decayMode, uint32_t aivNum, uint64_t ubSize,
                          uint32_t &outStateBufNum, uint32_t &outDotRowChunk)
{
    std::vector<uint32_t> candidates;
    if (dv <= 256) {
        candidates.push_back(dv);
    }
    constexpr uint32_t fixedCands[] = {256, 128, 64, 32, 16, 8};
    for (uint32_t c : fixedCands) {
        if (c < dv) {
            candidates.push_back(c);
        }
    }
    if (candidates.empty()) {
        candidates.push_back(dv);
    }

    auto fits = [&](uint32_t vs, uint32_t bufNum, uint32_t drc) -> bool {
        return EstimateFusedUbBytes(nv, dk, vs, stateFp32, hasG, hasGk, useGateInKernel, dtBiasFp32, decayMode, bufNum,
                                    drc) <= ubSize;
    };

    uint32_t maxFit = 0;
    for (uint32_t c : candidates) {
        if (fits(c, 1U, DOT_ROW_CHUNK_SMALL)) {
            maxFit = c;
            break;
        }
    }
    if (maxFit == 0) {
        outStateBufNum = 1U;
        outDotRowChunk = DOT_ROW_CHUNK_SMALL;
        return 0;
    }

    uint32_t bestV = maxFit;
    const uint64_t batchHeads = static_cast<uint64_t>(b) * static_cast<uint64_t>(nv);
    if (batchHeads < static_cast<uint64_t>(aivNum) && maxFit >= 32) {
        // Account for per-task fixed overhead (MTE2 latency, L2Norm/gating, Gram dots, sync fences)
        // so we only split V when it genuinely reduces per-core latency (e.g. keeping perCore small).
        constexpr uint64_t kPerTaskFixedRowEquiv = 64ULL;
        auto scoreWork = [&](uint32_t vs) -> uint64_t {
            uint64_t tiles = batchHeads * CeilDivU32(dv, vs);
            uint64_t perCore = (tiles + aivNum - 1) / aivNum;
            return perCore * (static_cast<uint64_t>(vs) + kPerTaskFixedRowEquiv);
        };
        uint64_t bestWork = scoreWork(bestV);
        for (uint32_t c : {64u, 32u}) {
            if (c < maxFit && c < dv && fits(c, 1U, DOT_ROW_CHUNK_SMALL)) {
                uint64_t w = scoreWork(c);
                if (w < bestWork) {
                    bestWork = w;
                    bestV = c;
                }
            }
        }
    }
    if (fits(bestV, 2U, DOT_ROW_CHUNK_LARGE)) {
        outStateBufNum = 2U;
        outDotRowChunk = DOT_ROW_CHUNK_LARGE;
    } else if (fits(bestV, 2U, DOT_ROW_CHUNK_SMALL)) {
        outStateBufNum = 2U;
        outDotRowChunk = DOT_ROW_CHUNK_SMALL;
    } else if (fits(bestV, 1U, DOT_ROW_CHUNK_LARGE)) {
        outStateBufNum = 1U;
        outDotRowChunk = DOT_ROW_CHUNK_LARGE;
    } else {
        outStateBufNum = 1U;
        outDotRowChunk = DOT_ROW_CHUNK_SMALL;
    }
    return bestV;
}

bool ExtractInner3DStride0(const gert::TilingContext *context, size_t idx, int64_t t, int64_t heads, int64_t dim,
                           const char *name, uint64_t &outStride0)
{
    const uint64_t minStride0 = static_cast<uint64_t>(heads) * static_cast<uint64_t>(dim);
    outStride0 = minStride0;
    const auto *stride = context->GetInputStride(idx);
    if (stride == nullptr || stride->GetDimNum() != 3) {
        return true;
    }
    const int64_t s0 = stride->GetStride(0);
    const int64_t s1 = stride->GetStride(1);
    const int64_t s2 = stride->GetStride(2);
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const bool innerOk = (dim == 1 || s2 == 1) && (heads == 1 || s1 == dim);
    const int64_t effS0 = (t == 1) ? static_cast<int64_t>(minStride0) : s0;
    if (!innerOk || effS0 < 0 || static_cast<uint64_t>(effS0) < minStride0 ||
        (static_cast<uint64_t>(effS0 - 1) * sizeof(uint16_t)) > kMaxU32) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Invalid %s strides: [%ld, %ld, %ld].", name, s0, s1, s2);
        return false;
    }
    outStride0 = static_cast<uint64_t>(effS0);
    return true;
}

bool ExtractInner2DStride0(const gert::TilingContext *context, size_t idx, int64_t t, int64_t cols, const char *name,
                           uint64_t &outStride0, bool isOptional = false)
{
    const uint64_t minStride0 = static_cast<uint64_t>(cols);
    outStride0 = minStride0;
    const auto *stride = isOptional ? context->GetOptionalInputStride(idx) : context->GetInputStride(idx);
    if (stride == nullptr || stride->GetDimNum() != 2) {
        return true;
    }
    const int64_t s0 = stride->GetStride(0);
    const int64_t s1 = stride->GetStride(1);
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const int64_t effS0 = (t == 1) ? static_cast<int64_t>(minStride0) : s0;
    if ((cols > 1 && s1 != 1) || effS0 < 0 || static_cast<uint64_t>(effS0) < minStride0 ||
        (static_cast<uint64_t>(effS0 - 1) * sizeof(uint16_t)) > kMaxU32) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Invalid %s strides: [%ld, %ld].", name, s0, s1);
        return false;
    }
    outStride0 = static_cast<uint64_t>(effS0);
    return true;
}

} // namespace

ge::graphStatus TilingPrepareForFusedCurrentGatedDeltaRuleReplayssm(gert::TilingParseContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *compileInfo = context->GetCompiledInfo<FusedCurrentGatedDeltaRuleReplayssmCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    compileInfo->reserved = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedCurrentGatedDeltaRuleReplayssmTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (aivNum == 0 || ubSize == 0 || ubSize > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Invalid platform parameters: aivNum=%u, ubSize=%lu.", aivNum,
                ubSize);
        return ge::GRAPH_FAILED;
    }

    for (size_t idx = QUERY_INDEX; idx <= PREV_BANK_INDEX; ++idx) {
        if (context->GetInputShape(idx) == nullptr || context->GetInputDesc(idx) == nullptr) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Required input %zu shape or desc is null.", idx);
            return ge::GRAPH_FAILED;
        }
    }

    if (context->GetInputDesc(QUERY_INDEX)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(KEY_INDEX)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(VALUE_INDEX)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(BETA_INDEX)->GetDataType() != ge::DT_BF16 ||
        context->GetInputDesc(D_WINDOW_INDEX)->GetDataType() != ge::DT_FLOAT16 ||
        context->GetInputDesc(K_WINDOW_INDEX)->GetDataType() != ge::DT_FLOAT16 ||
        context->GetInputDesc(DECAY_WINDOW_INDEX)->GetDataType() != ge::DT_FLOAT ||
        context->GetInputDesc(ACTUAL_SEQ_LENGTHS_INDEX)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(SSM_STATE_INDICES_INDEX)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(BUF_STATE_INDICES_INDEX)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(PREV_ACCEPTED_INDEX)->GetDataType() != ge::DT_INT32 ||
        context->GetInputDesc(PREV_BANK_INDEX)->GetDataType() != ge::DT_INT32) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Unsupported dtype on required input tensor.");
        return ge::GRAPH_FAILED;
    }

    const auto &qShape = context->GetInputShape(QUERY_INDEX)->GetOriginShape();
    const auto &kShape = context->GetInputShape(KEY_INDEX)->GetOriginShape();
    const auto &vShape = context->GetInputShape(VALUE_INDEX)->GetOriginShape();
    const auto &betaShape = context->GetInputShape(BETA_INDEX)->GetOriginShape();
    const auto &stShape = context->GetInputShape(STATE_INDEX)->GetOriginShape();
    const auto &dShape = context->GetInputShape(D_WINDOW_INDEX)->GetOriginShape();
    const auto &kwShape = context->GetInputShape(K_WINDOW_INDEX)->GetOriginShape();
    const auto &decShape = context->GetInputShape(DECAY_WINDOW_INDEX)->GetOriginShape();
    const auto &slShape = context->GetInputShape(ACTUAL_SEQ_LENGTHS_INDEX)->GetOriginShape();
    const auto &sIdxShape = context->GetInputShape(SSM_STATE_INDICES_INDEX)->GetOriginShape();
    const auto &bIdxShape = context->GetInputShape(BUF_STATE_INDICES_INDEX)->GetOriginShape();
    const auto &paShape = context->GetInputShape(PREV_ACCEPTED_INDEX)->GetOriginShape();
    const auto &pbShape = context->GetInputShape(PREV_BANK_INDEX)->GetOriginShape();

    if (!CheckRank(qShape, 3, "query") || !CheckRank(kShape, 3, "key") || !CheckRank(vShape, 3, "value") ||
        !CheckRank(betaShape, 2, "beta") || !CheckRank(stShape, 4, "state") || !CheckRank(dShape, 5, "d_window") ||
        !CheckRank(kwShape, 5, "k_window") || !CheckRank(slShape, 1, "actual_seq_lengths") ||
        !CheckRank(sIdxShape, 1, "ssm_state_indices") || !CheckRank(bIdxShape, 1, "buf_state_indices") ||
        !CheckRank(paShape, 1, "prev_accepted_tokens") || !CheckRank(pbShape, 1, "prev_bank")) {
        return ge::GRAPH_FAILED;
    }

    const int64_t t = qShape.GetDim(0);
    const int64_t nk = qShape.GetDim(1);
    const int64_t dk = qShape.GetDim(2);
    const int64_t nv = vShape.GetDim(1);
    const int64_t dv = vShape.GetDim(2);
    const int64_t sBlockNum = stShape.GetDim(0);
    const int64_t bufSlots = dShape.GetDim(0);
    const int64_t numBanks = dShape.GetDim(1);
    const int64_t windowLen = dShape.GetDim(3);
    const int64_t b = slShape.GetDim(0);

    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (t <= 0 || t > kMaxU32 || b <= 0 || b > kMaxU32 || sBlockNum <= 0 || sBlockNum > kMaxU32 || bufSlots <= 0 ||
        bufSlots > kMaxU32 || numBanks != 2 || windowLen <= 0 || windowLen > MAX_WINDOW_LEN || nk <= 0 ||
        nk > MAX_HEAD_NUM || nv <= 0 || nv > MAX_HEAD_NUM || dk <= 0 || dk > MAX_HEAD_DIM || dv <= 0 ||
        dv > MAX_HEAD_DIM || (nv % nk != 0)) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm",
                "Invalid dims: T=%ld B=%ld sBlocks=%ld bufSlots=%ld banks=%ld W=%ld Nk=%ld Nv=%ld Dk=%ld Dv=%ld.", t,
                b, sBlockNum, bufSlots, numBanks, windowLen, nk, nv, dk, dv);
        return ge::GRAPH_FAILED;
    }

    if (kShape.GetDim(0) != t || kShape.GetDim(1) != nk || kShape.GetDim(2) != dk || vShape.GetDim(0) != t ||
        betaShape.GetDim(0) != t || betaShape.GetDim(1) != nv || stShape.GetDim(1) != nv || stShape.GetDim(2) != dv ||
        stShape.GetDim(3) != dk || dShape.GetDim(2) != nv || dShape.GetDim(4) != dv || kwShape.GetDim(0) != bufSlots ||
        kwShape.GetDim(1) != 2 || kwShape.GetDim(2) != nk || kwShape.GetDim(3) != windowLen ||
        kwShape.GetDim(4) != dk || sIdxShape.GetDim(0) != b || bIdxShape.GetDim(0) != b || paShape.GetDim(0) != b ||
        pbShape.GetDim(0) != b) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Input tensor shapes mismatch.");
        return ge::GRAPH_FAILED;
    }

    uint32_t decayMode = FUSED_DECAY_MODE_SCALAR;
    if (decShape.GetDimNum() == 4) {
        if (decShape.GetDim(0) != bufSlots || decShape.GetDim(1) != 2 || decShape.GetDim(2) != nv ||
            decShape.GetDim(3) != windowLen) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "4D decay_window shape mismatch.");
            return ge::GRAPH_FAILED;
        }
        decayMode = FUSED_DECAY_MODE_SCALAR;
    } else if (decShape.GetDimNum() == 5) {
        if (decShape.GetDim(0) != bufSlots || decShape.GetDim(1) != 2 || decShape.GetDim(2) != nv ||
            decShape.GetDim(3) != windowLen || decShape.GetDim(4) != dk) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "5D decay_window shape mismatch.");
            return ge::GRAPH_FAILED;
        }
        decayMode = FUSED_DECAY_MODE_VECTOR;
    } else {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "decay_window must be 4D or 5D.");
        return ge::GRAPH_FAILED;
    }

    float scaleValue = 1.0f;
    bool useQkL2Norm = false;
    bool useGateInKernel = false;
    bool useBetaSigmoid = false;
    if (context->GetAttrs() != nullptr) {
        if (context->GetAttrs()->GetAttrPointer<float>(0) != nullptr) {
            scaleValue = *(context->GetAttrs()->GetAttrPointer<float>(0));
        }
        if (context->GetAttrs()->GetAttrPointer<bool>(1) != nullptr) {
            useQkL2Norm = *(context->GetAttrs()->GetAttrPointer<bool>(1));
        }
        if (context->GetAttrs()->GetAttrPointer<bool>(2) != nullptr) {
            useGateInKernel = *(context->GetAttrs()->GetAttrPointer<bool>(2));
        }
        if (context->GetAttrs()->GetAttrPointer<bool>(3) != nullptr) {
            useBetaSigmoid = *(context->GetAttrs()->GetAttrPointer<bool>(3));
        }
    }

    const auto *gDesc = context->GetOptionalInputDesc(G_INDEX);
    const auto *gShapePtr = context->GetOptionalInputShape(G_INDEX);
    const bool hasG = (gDesc != nullptr && gShapePtr != nullptr);

    const auto *gkDesc = context->GetOptionalInputDesc(GK_INDEX);
    const auto *gkShapePtr = context->GetOptionalInputShape(GK_INDEX);
    const bool hasGk = (gkDesc != nullptr && gkShapePtr != nullptr);

    if (hasG) {
        if (gDesc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "g dtype must be FP32.");
            return ge::GRAPH_FAILED;
        }
        const auto &gShape = gShapePtr->GetOriginShape();
        if (!CheckRank(gShape, 2, "g") || gShape.GetDim(0) != t || gShape.GetDim(1) != nv) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "g shape must be [T, Nv].");
            return ge::GRAPH_FAILED;
        }
    }
    if (hasGk) {
        if (gkDesc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "gk dtype must be FP32.");
            return ge::GRAPH_FAILED;
        }
        const auto &gkShape = gkShapePtr->GetOriginShape();
        if (!CheckRank(gkShape, 3, "gk") || gkShape.GetDim(0) != t || gkShape.GetDim(1) != nv ||
            gkShape.GetDim(2) != dk) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "gk shape must be [T, Nv, Dk].");
            return ge::GRAPH_FAILED;
        }
        if (decayMode != FUSED_DECAY_MODE_VECTOR) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "5D decay_window is required when gk is provided.");
            return ge::GRAPH_FAILED;
        }
    }

    bool dtBiasFp32 = true;
    uint64_t aStride0 = static_cast<uint64_t>(nv);
    if (useGateInKernel) {
        const auto *aDesc = context->GetOptionalInputDesc(A_INDEX);
        const auto *aShapePtr = context->GetOptionalInputShape(A_INDEX);
        const auto *aLogDesc = context->GetOptionalInputDesc(A_LOG_INDEX);
        const auto *aLogShapePtr = context->GetOptionalInputShape(A_LOG_INDEX);
        const auto *dtBiasDesc = context->GetOptionalInputDesc(DT_BIAS_INDEX);
        const auto *dtBiasShapePtr = context->GetOptionalInputShape(DT_BIAS_INDEX);
        if (hasG || aDesc == nullptr || aShapePtr == nullptr || aLogDesc == nullptr || aLogShapePtr == nullptr ||
            dtBiasDesc == nullptr || dtBiasShapePtr == nullptr) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm",
                    "use_gate_in_kernel requires a, A_log, dt_bias and prohibits g.");
            return ge::GRAPH_FAILED;
        }
        if (aDesc->GetDataType() != ge::DT_BF16 || aLogDesc->GetDataType() != ge::DT_FLOAT ||
            (dtBiasDesc->GetDataType() != ge::DT_FLOAT && dtBiasDesc->GetDataType() != ge::DT_BF16)) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Invalid dtype for a, A_log, or dt_bias.");
            return ge::GRAPH_FAILED;
        }
        dtBiasFp32 = (dtBiasDesc->GetDataType() == ge::DT_FLOAT);
        const auto &aShape = aShapePtr->GetOriginShape();
        const auto &aLogShape = aLogShapePtr->GetOriginShape();
        const auto &dtBiasShape = dtBiasShapePtr->GetOriginShape();
        if (!CheckRank(aShape, 2, "a") || aShape.GetDim(0) != t || aShape.GetDim(1) != nv ||
            !CheckRank(aLogShape, 1, "A_log") || aLogShape.GetDim(0) != nv ||
            !CheckRank(dtBiasShape, 1, "dt_bias") || dtBiasShape.GetDim(0) != nv) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Shape mismatch for a, A_log, or dt_bias.");
            return ge::GRAPH_FAILED;
        }
        if (!ExtractInner2DStride0(context, A_INDEX, t, nv, "a", aStride0, true)) {
            return ge::GRAPH_FAILED;
        }
    }

    const auto stateDtype = context->GetInputDesc(STATE_INDEX)->GetDataType();
    if (stateDtype != ge::DT_FLOAT && stateDtype != ge::DT_BF16) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "state dtype must be FP32 or BF16.");
        return ge::GRAPH_FAILED;
    }
    const bool stateFp32 = (stateDtype == ge::DT_FLOAT);

    const uint64_t minStateStride1 = static_cast<uint64_t>(dv) * static_cast<uint64_t>(dk);
    uint64_t stateStride1 = minStateStride1;
    uint64_t stateStride0 = static_cast<uint64_t>(nv) * stateStride1;
    const auto *strideState = context->GetInputStride(STATE_INDEX);
    if (strideState != nullptr && strideState->GetDimNum() == 4) {
        const int64_t s0 = strideState->GetStride(0);
        const int64_t s1 = strideState->GetStride(1);
        const int64_t s2 = strideState->GetStride(2);
        const int64_t s3 = strideState->GetStride(3);
        const int64_t effS1 = (nv == 1) ? static_cast<int64_t>(minStateStride1) : s1;
        const int64_t effS0 = (sBlockNum == 1) ? (nv * effS1) : s0;
        if ((dv > 1 && s2 != dk) || (dk > 1 && s3 != 1) || effS1 < 0 || effS0 < 0 ||
            static_cast<uint64_t>(effS1) < minStateStride1 ||
            static_cast<uint64_t>(effS0) < static_cast<uint64_t>(nv) * static_cast<uint64_t>(effS1)) {
            OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm",
                    "Invalid state strides: [%ld, %ld, %ld, %ld] for nv=%ld dv=%ld dk=%ld.", s0, s1, s2, s3, nv, dv,
                    dk);
            return ge::GRAPH_FAILED;
        }
        stateStride0 = static_cast<uint64_t>(effS0);
        stateStride1 = static_cast<uint64_t>(effS1);
    }

    uint64_t qStride0 = static_cast<uint64_t>(nk) * static_cast<uint64_t>(dk);
    uint64_t kStride0 = qStride0;
    uint64_t vStride0 = static_cast<uint64_t>(nv) * static_cast<uint64_t>(dv);
    uint64_t betaStride0 = static_cast<uint64_t>(nv);
    if (!ExtractInner3DStride0(context, QUERY_INDEX, t, nk, dk, "query", qStride0) ||
        !ExtractInner3DStride0(context, KEY_INDEX, t, nk, dk, "key", kStride0) ||
        !ExtractInner3DStride0(context, VALUE_INDEX, t, nv, dv, "value", vStride0) ||
        !ExtractInner2DStride0(context, BETA_INDEX, t, nv, "beta", betaStride0)) {
        return ge::GRAPH_FAILED;
    }

    uint32_t stateBufNum = 1U;
    uint32_t dotRowChunk = DOT_ROW_CHUNK_SMALL;
    const uint32_t vStep = SelectFusedVStep(static_cast<uint32_t>(b), static_cast<uint32_t>(nv),
                                            static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), stateFp32, hasG,
                                            hasGk, useGateInKernel, dtBiasFp32, decayMode, aivNum, ubSize, stateBufNum,
                                            dotRowChunk);
    if (vStep == 0) {
        OP_LOGE("FusedCurrentGatedDeltaRuleReplayssm", "Insufficient UB (%lu B) for Dk=%ld Dv=%ld.", ubSize, dk, dv);
        return ge::GRAPH_FAILED;
    }

    const uint32_t numVTiles = CeilDivU32(static_cast<uint32_t>(dv), vStep);
    const uint64_t totalTasks64 =
        static_cast<uint64_t>(b) * static_cast<uint64_t>(nv) * static_cast<uint64_t>(numVTiles);
    if (totalTasks64 == 0 || totalTasks64 > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalTasks = static_cast<uint32_t>(totalTasks64);
    const uint32_t usedCores = std::min(aivNum, totalTasks);

    FusedCurrentGatedDeltaRuleReplayssmTilingData td{};
    td.vectorCoreNum = usedCores;
    td.ubTotalBytes = static_cast<uint32_t>(ubSize);
    td.ubTmpBytes = static_cast<uint32_t>(ComputeFusedTmpBufBytes(
        static_cast<uint32_t>(nv), static_cast<uint32_t>(dk), vStep, stateFp32, hasG, hasGk, useGateInKernel,
        dtBiasFp32, decayMode, stateBufNum, dotRowChunk));
    td.t = static_cast<uint32_t>(t);
    td.nk = static_cast<uint32_t>(nk);
    td.dk = static_cast<uint32_t>(dk);
    td.nv = static_cast<uint32_t>(nv);
    td.dv = static_cast<uint32_t>(dv);
    td.sBlockNum = static_cast<uint32_t>(sBlockNum);
    td.bufSlots = static_cast<uint32_t>(bufSlots);
    td.windowLen = static_cast<uint32_t>(windowLen);
    td.b = static_cast<uint32_t>(b);
    td.vStep = vStep;
    td.numVTiles = numVTiles;
    td.totalTasks = totalTasks;
    td.workMatElems = ComputeFusedWorkMatElems(static_cast<uint32_t>(dk), vStep, dotRowChunk);
    td.stateBufNum = stateBufNum;
    td.scale = scaleValue;
    td.hasG = hasG ? 1U : 0U;
    td.hasGk = hasGk ? 1U : 0U;
    td.decayMode = decayMode;
    td.dotRowChunk = dotRowChunk;
    td.useQkL2Norm = useQkL2Norm ? 1U : 0U;
    td.useGateInKernel = useGateInKernel ? 1U : 0U;
    td.useBetaSigmoid = useBetaSigmoid ? 1U : 0U;
    td.dtBiasFp32 = dtBiasFp32 ? 1U : 0U;
    td.stateStride0 = stateStride0;
    td.stateStride1 = stateStride1;
    td.qStride0 = qStride0;
    td.kStride0 = kStride0;
    td.vStride0 = vStride0;
    td.betaStride0 = betaStride0;
    td.aStride0 = aStride0;

    const bool fastGdnFused = (!hasG && !hasGk && useGateInKernel && useBetaSigmoid && useQkL2Norm &&
                               decayMode == FUSED_DECAY_MODE_SCALAR && dk == 128);
    const uint64_t tilingKey = fastGdnFused
                                   ? (stateFp32 ? FUSED_TILING_KEY_FP32_FAST_GDN : FUSED_TILING_KEY_BF16_FAST_GDN)
                                   : (stateFp32 ? FUSED_TILING_KEY_FP32_STATE : FUSED_TILING_KEY_BF16_STATE);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(usedCores);

    if (context->GetRawTilingData() == nullptr ||
        context->GetRawTilingData()->GetCapacity() < sizeof(FusedCurrentGatedDeltaRuleReplayssmTilingData)) {
        return ge::GRAPH_FAILED;
    }
    if (memcpy_s(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity(), &td,
                 sizeof(td)) != EOK) {
        return ge::GRAPH_FAILED;
    }
    context->GetRawTilingData()->SetDataSize(sizeof(td));

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedCurrentGatedDeltaRuleReplayssm)
    .Tiling(FusedCurrentGatedDeltaRuleReplayssmTilingFunc)
    .TilingParse<FusedCurrentGatedDeltaRuleReplayssmCompileInfo>(
        TilingPrepareForFusedCurrentGatedDeltaRuleReplayssm);

} // namespace optiling
