/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hisparse_service_vector_mla.h
 * \brief
 */
#ifndef HISPARSE_QUANT_SFA_SERVICE_VECTOR_MLA_H
#define HISPARSE_QUANT_SFA_SERVICE_VECTOR_MLA_H

#include "hisparse_common_arch35.h"
#include "kernel_operator_list_tensor_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "lib/matmul_intf.h"
#include "../common/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
#include "../common/arch35/vf/vf_flashupdate_new.h"
#include "../hisparse_contract.h"
#include "../hisparse_schedule.h"

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace matmul;

namespace BaseApi {

TEMPLATES_DEF
class QSFAVectorService {
public:
    static_assert(sizeof(KV_T) == 1, "packed C8 KV transport requires one-byte elements");
    // BUFFER的字节数
    static constexpr uint32_t BUFFER_SIZE_BYTE_32B = hisparse_detail::DATA_BLOCK_BYTES;
    /* =================编译期常量的基本块信息================= */
    static constexpr uint32_t s1BaseSize = hisparse_detail::QUERY_TILE_SIZE;
    static constexpr uint32_t s2BaseSize = hisparse_detail::A5_S2_TILE;
    static constexpr uint32_t vec1Srcstride = (s1BaseSize >> 1) + 1;
    static constexpr uint32_t dVTemplateType = hisparse_detail::ATTENTION_OUTPUT_DIM;
    static constexpr uint32_t qsfaDTemplateAlign64 = Align64Func(dVTemplateType);
    static constexpr uint32_t dVTemplateTypeInput = hisparse_detail::ALIGNED_KV_ROW_BYTES;
    static constexpr float R0 = 1.0f;
    static constexpr uint64_t SYNC_SINKS_BUF_FLAG = 6;

    // ==================== Functions ======================
    __aicore__ inline QSFAVectorService() {};
    __aicore__ inline void InitVecBlock(TPipe *pipe, const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla *__restrict tiling,
        CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx, __gm__ uint8_t *actualSeqLengthsQ,
        GM_ADDR srcIds)
    {
        if ASCEND_IS_AIV {
            tilingData = tiling;
            tPipe = pipe;
            sourcesGm.SetGlobalBuffer((__gm__ int32_t *)srcIds);
            if (actualSeqLengthsQ != nullptr) {
                cuSeqlensQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ);
            }

            this->InitCubeVecSharedParams(sharedParams, aicIdx, subBlockIdx);
            this->GetExtremeValue(this->negativeFloatScalar);
        }
    }

    __aicore__ inline void InitSourceAwareGather(GM_ADDR dram, GM_ADDR sourceTable, GM_ADDR residentTable,
        GM_ADDR misses, GM_ADDR firstFill, const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla *td,
        bool enabled, GM_ADDR prefetchWorkspace)
    {
        dramGm.SetGlobalBuffer((__gm__ uint8_t *)dram);
        sourceTableGm.SetGlobalBuffer((__gm__ int32_t *)sourceTable);
        residentTableGm.SetGlobalBuffer((__gm__ int32_t *)residentTable);
        firstFillGm.SetGlobalBuffer((__gm__ int32_t *)firstFill);
        missesGm.SetGlobalBuffer((__gm__ int32_t *)misses);
        copyTiling = td; sourceAware = enabled;
        queryBatch = -1; queryRoute = -1; ownerBatch = -1; ownerQuery = -1;
        prefetchGm.SetGlobalBuffer((__gm__ uint8_t *)prefetchWorkspace);
        prefetchedUntil = 0; pendingRows = 0;
    }
    __aicore__ inline void SubmitMissPrefetch(const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CompleteMissPrefetch();
    __aicore__ inline bool OwnsMiss(uint32_t index) const
    {
        return hisparse_detail::OwnsMissIndex(index, GetBlockIdx(), IS_SPLIT_G);
    }

    // 初始化LocalTensor
    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo);
    // 初始化attentionOutGM
    __aicore__ inline void CleanOutput(__gm__ uint8_t *attentionOut, ConstInfo &constInfo);
    __aicore__ inline void InitGlobalBuffer(GM_ADDR cache, GM_ADDR dstSlots, GM_ADDR hotTable);
    __aicore__ inline void InitOutputSingleCore(ConstInfo &constInfo);
    __aicore__ inline void ProcessVec0(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
        Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo);
    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void ProcessVec2(mm2ResPos &bmm2ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo);

private:
    __aicore__ inline void ProcessVec1SoftmaxDispatchQSFA(LocalTensor<Q_T> &stage1CastTensor,
        LocalTensor<T> &mmRes, LocalTensor<float> &sumUb, LocalTensor<float> &maxUb,
        LocalTensor<T> &apiTmpBuffer, RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void ProcessSparseKv(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CalSparseCalSize(const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline int64_t SourceOffset(int32_t token);
    __aicore__ inline int64_t HotOffset(int32_t slot);
    __aicore__ inline int64_t AttentionOffset(uint32_t index);
    __aicore__ inline void CopyInKvPair(LocalTensor<uint8_t> packed, int64_t row,
        int64_t firstOffset, int64_t secondOffset);
    __aicore__ inline void DequantKv(LocalTensor<Q_T> antiKvTensorAsB16, LocalTensor<uint8_t> srcTensor, int64_t dealRow,
        ConstInfo &constInfo);
    __aicore__ inline void CopyOutKvUb2L1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        LocalTensor<Q_T> antiKvTensorAsB16, int64_t dealRow, int64_t s2StartIdx,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CopyOutKvUb2Gm(Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        LocalTensor<Q_T> antiKvTensorAsB16, int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo,
        ConstInfo &constInfo);
    __aicore__ inline void CopyOutMrgeResult(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        int64_t mte2Size, int64_t mte3Size, int64_t s2keyOffset, int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline void CopyInSingleKv(LocalTensor<uint8_t> packed, int64_t row, int64_t offset);
    /* VEC2_RES_T 表示bmm2ResUb当前的类型，VEC2_RES_T = Q_T那么不需要做Cast。另外，无效行场景当前默认需要做Cast */
    using VEC2_RES_T = T;
    template <typename VEC2_RES_T>
    __aicore__ inline void Bmm2DataCopyOut(RunInfo &runInfo, ConstInfo &constInfo,
        LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t qsfaVec2CalcSize = 0);
    template <typename VEC2_RES_T>
    __aicore__ inline void CopyOutAttentionOut(
        RunInfo &runInfo, ConstInfo &constInfo, LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx,
        int64_t qsfaVec2CalcSize);
    __aicore__ inline void SoftmaxInitBuffer();
    __aicore__ inline void InitCubeVecSharedParams(CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx);
    __aicore__ inline void ComputeNeedInitQSFA(CVSharedParams &sharedParams) const;
    __aicore__ inline void GetExtremeValue(T &negativeScalar);

    TPipe *tPipe;
    const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla *__restrict tilingData;

    GlobalTensor<OUTPUT_T> attentionOutGm;
    // Packed rows contain FP8 latent, RoPE and scales: MTE copies opaque bytes.
    // Do not construct scalar FP8 padding values; only VF dequant interprets KV_T.
    GlobalTensor<uint8_t> keyGm;
    GlobalTensor<uint8_t> dramGm;
    GlobalTensor<int32_t> sourceTableGm, residentTableGm, sourcesGm, missesGm, firstFillGm;
    const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla *copyTiling = nullptr;
    bool sourceAware = false;
    int32_t queryBatch = -1, queryRoute = -1;
    uint32_t queryBegin = 0, queryIndex = 0, queryMisses = 0;
    uint64_t queryRow = 0, hotTableRow = 0, residentTableRow = 0, sourceTableRow = 0, prefetchRow = 0;
    int32_t ownerBatch = -1, ownerQuery = -1;
    // Local bitset of slots already owned by earlier queries of this request.
    // Independent of timing: all miss gathers still read DRAM, never another core's HBM write.
    uint32_t earlierMissSlots[hisparse_detail::OWNER_BITMAP_WORD_COUNT];
    GlobalTensor<uint8_t> prefetchGm;
    TBuf<> missPrefetchBuf;
    uint32_t prefetchedUntil = 0, pendingRows = 0, pendingEnd = 0;
    uint32_t pendingIndices[hisparse_detail::MISS_PREFETCH_ROWS];
    int64_t pendingDestinations[hisparse_detail::MISS_PREFETCH_ROWS];
    event_t missReadEvent;
    __aicore__ inline void PrepareQuery(const RunInfo &runInfo, const ConstInfo &constInfo)
    {
        if (queryBatch != runInfo.boIdx) {
            queryBatch = runInfo.boIdx;
            queryRoute = -1;
            if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
                queryBegin = runInfo.boIdx == 0 ? 0 : cuSeqlensQGm.GetValue(runInfo.boIdx - 1);
            } else {
                queryBegin = runInfo.boIdx * constInfo.s1Size;
            }
            hotTableRow = static_cast<uint64_t>(runInfo.boIdx) * copyTiling->hotTableStride;
            residentTableRow = static_cast<uint64_t>(runInfo.boIdx) * copyTiling->residentTableStride;
            sourceTableRow = static_cast<uint64_t>(runInfo.boIdx) * copyTiling->sourceTableStride;
        }
        if (queryRoute == runInfo.s1oIdx) return;
        queryRoute = runInfo.s1oIdx;
        queryIndex = queryBegin + runInfo.s1oIdx;
        queryRow = static_cast<uint64_t>(queryIndex) * constInfo.sparseBlockCount;
        queryMisses = sourceAware && firstFillGm.GetValue(runInfo.boIdx) == 0 ? missesGm.GetValue(queryIndex) : 0;
        ASSERT(queryMisses <= runInfo.s2EndIdx &&
            queryMisses <= hisparse_detail::FUSED_MISS_CAPACITY);
        prefetchRow = hisparse_detail::MissPrefetchRowOffset(queryIndex);
    }
    __aicore__ inline void PrepareOwners(uint32_t batch, uint32_t query)
    {
        if (ownerBatch == static_cast<int32_t>(batch) && ownerQuery == static_cast<int32_t>(query)) return;
        const auto scan = hisparse_detail::PlanOwnerScan(ownerBatch, ownerQuery, batch, queryBegin, query);
        if (scan.reset) {
            for (uint32_t i = 0; i < hisparse_detail::OWNER_BITMAP_WORD_COUNT; ++i) {
                earlierMissSlots[i] = 0;
            }
        }
        for (uint32_t t = scan.begin; t < query; ++t) {
            const uint32_t count = missesGm.GetValue(t);
            for (uint32_t i = 0; i < count; ++i) {
                const int32_t slot = dstSlotsGm.GetValue(
                    static_cast<uint64_t>(t) *
                        copyTiling->baseParams.sparseBlockCount + i);
                ASSERT(slot >= 0);
                // COPY_CAPACITY bounds plan length, not the logical Hot slot ID.
                // Keep the bitmap optimization for common slots without indexing
                // beyond it when the Hot table contains a larger logical slot.
                if (slot >= 0 && slot < hisparse_detail::OWNER_SLOT_CAPACITY) {
                    earlierMissSlots[slot / hisparse_detail::BITMAP_WORD_BITS] |=
                        1U << (slot % hisparse_detail::BITMAP_WORD_BITS);
                }
            }
        }
        ownerBatch = batch;
        ownerQuery = query;
        prefetchedUntil = 0;
    }
    __aicore__ inline bool HasEarlierMissOwner(int32_t slot) const
    {
        if (slot < 0) return false;
        if (slot < hisparse_detail::OWNER_SLOT_CAPACITY) {
            return (earlierMissSlots[slot / hisparse_detail::BITMAP_WORD_BITS] &
                (1U << (slot % hisparse_detail::BITMAP_WORD_BITS))) != 0;
        }
        // Rare wide-table case: determine the same earliest-query owner without
        // widening the fixed on-chip bitmap or issuing duplicate HBM writes.
        for (uint32_t t = queryBegin; t < queryIndex; ++t) {
            for (int32_t i = 0; i < missesGm.GetValue(t); ++i) {
                if (dstSlotsGm.GetValue(static_cast<uint64_t>(t) *
                        copyTiling->baseParams.sparseBlockCount + i) == slot) return true;
            }
        }
        return false;
    }
    __aicore__ inline void EnqueueSourceAwareKv(uint32_t indexBase, int64_t first,
        uint32_t count, int64_t *writebacks);
    __aicore__ inline void ProcessSourceAwareKv(
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo, uint32_t indexBase);
    GlobalTensor<int32_t> dstSlotsGm;
    GlobalTensor<int32_t> hotTableGm;
    GlobalTensor<int32_t> cuSeqlensQGm;

    TBuf<> commonTBuf; // common的复用空间
    TQue<QuePosition::VECOUT, 1> stage1OutQue[2]; // 2份表示可能存在pingpong
    TQue<QuePosition::VECIN, hisparse_detail::SOURCE_GATHER_BUFFER_COUNT> stage0InQue;
    TQue<QuePosition::VECOUT, hisparse_detail::SOURCE_GATHER_BUFFER_COUNT> stage0OutQue;
    TBuf<> stage2OutBuf;
    TEventID mte3ToVId[2]; // 存放MTE3_V的eventId, 2份表示可能存在pingpong
    TEventID vToMte3Id[2]; // 存放V_MTE3的eventId, 2份表示可能存在pingpong
    TBuf<> softmaxMaxBuf[2];
    TBuf<> softmaxSumBuf[2];
    TBuf<> softmaxExpBuf[2];

    T negativeFloatScalar;
    int64_t qsfaSparseCalSize;
    int64_t sparseS2Start;
    int64_t sparseS2End;
};


TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline int64_t QSFAVectorService<TEMPLATE_ARGS>::SourceOffset(int32_t token)
{
    return hisparse_detail::RowOffsetInRequest(sourceTableGm, copyTiling->sourceWidth,
        copyTiling->dramPhysicalBlocks, sourceTableRow, copyTiling->dramPageStride, token, *copyTiling);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline int64_t QSFAVectorService<TEMPLATE_ARGS>::HotOffset(int32_t slot)
{
    return hisparse_detail::RowOffsetInRequest(hotTableGm, copyTiling->hotWidth,
        copyTiling->hbmPhysicalBlocks, hotTableRow, copyTiling->hbmPageStride, slot, *copyTiling, true);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline int64_t QSFAVectorService<TEMPLATE_ARGS>::AttentionOffset(uint32_t index)
{
    const auto source = sourcesGm.GetValue(queryRow + index);
    const auto resident = hisparse_detail::RowOffsetInRequest(residentTableGm,
        copyTiling->residentWidth, copyTiling->hbmPhysicalBlocks, residentTableRow,
        copyTiling->hbmPageStride, source, *copyTiling, true, true);
    return resident >= 0 ? resident : HotOffset(dstSlotsGm.GetValue(queryRow + index));
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CopyInSingleKv(
    LocalTensor<uint8_t> packed, int64_t row, int64_t offset)
{
    using namespace hisparse_detail;
    ASSERT(offset >= 0);
    if (offset < 0) return;
    DataCopyPad(packed[row * ALIGNED_KV_ROW_BYTES], keyGm[offset],
        DataCopyExtParams{1, PACKED_KV_ROW_BYTES, 0, 0, 0},
        DataCopyPadExtParams<uint8_t>{true, 0, KV_ROW_PADDING_BYTES, 0});
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CopyInKvPair(
    LocalTensor<uint8_t> packed, int64_t row, int64_t firstOffset, int64_t secondOffset)
{
    using namespace hisparse_detail;
    if (firstOffset >= 0 && secondOffset >= 0) {
        const bool reversed = secondOffset < firstOffset;
        const int64_t lowerOffset = reversed ? secondOffset : firstOffset;
        const int64_t upperOffset = reversed ? firstOffset : secondOffset;
        const int64_t gap = upperOffset - lowerOffset - PACKED_KV_ROW_BYTES;
        if (gap >= 0 && gap < INT32_MAX) {
            // Both rows belong to this tile. Reading them in address order
            // keeps each key, value and its scales together.
            DataCopyExtParams params{2, PACKED_KV_ROW_BYTES, 0, 0, 0};
            params.srcStride = gap;
            DataCopyPad(packed[row * ALIGNED_KV_ROW_BYTES], keyGm[lowerOffset], params,
                DataCopyPadExtParams<uint8_t>{true, 0, KV_ROW_PADDING_BYTES, 0});
            return;
        }
    }
    CopyInSingleKv(packed, row, firstOffset);
    if (secondOffset >= 0) CopyInSingleKv(packed, row + 1, secondOffset);
}

// fp8->fp32
static constexpr MicroAPI::CastTrait castTraitFp8_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// fp32->fp16
static constexpr MicroAPI::CastTrait castTraitFp8_3 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// int8->half
static constexpr MicroAPI::CastTrait castTraitint8_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                        MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// half->fp32
static constexpr MicroAPI::CastTrait castTraithalf_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                        MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename Q_T, typename KV_T>
__simd_vf__ void AntiquantVFImplFp8D448(__ubuf__ int8_t* ubSrcAddr, __ubuf__ Q_T* ubDstAddr, // output first
    __ubuf__ float* ubScaleSrcAddr, uint32_t dealRowCount)
{
    uint32_t combineDim = hisparse_detail::ALIGNED_KV_ROW_BYTES;
    MicroAPI::RegTensor<KV_T> vKvData0;
    MicroAPI::RegTensor<KV_T> vKvData1;
    MicroAPI::RegTensor<half> vKvDataHalf0;
    MicroAPI::RegTensor<half> vKvDataHalf1;
    MicroAPI::RegTensor<half> vCastHalfRes0;
    MicroAPI::RegTensor<half> vCastHalfRes1;
    MicroAPI::RegTensor<float> vCastFp32Res0;
    MicroAPI::RegTensor<float> vCastFp32Res1;
    MicroAPI::RegTensor<float> vMulRes0;
    MicroAPI::RegTensor<float> vMulRes1;
    MicroAPI::RegTensor<float> vScale0;
    MicroAPI::RegTensor<float> vScale1;
    MicroAPI::RegTensor<Q_T> vCastRes0;
    MicroAPI::RegTensor<Q_T> vCastRes1;
    MicroAPI::RegTensor<Q_T> vCastResPack0;
    MicroAPI::RegTensor<Q_T> vCastResPack1;

    MicroAPI::MaskReg kvTypeMaskAll = MicroAPI::CreateMask<KV_T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg kvRopeTypeMaskAll = MicroAPI::CreateMask<Q_T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg int8MaskAll = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg fp32MaskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    uint32_t blockStride = hisparse_detail::SOURCE_GATHER_ROWS + 1; // +1 to solve bank conflict
    uint32_t repeatStride = 1;
    const uint32_t nopeDim = hisparse_detail::ATTENTION_OUTPUT_DIM;
    const uint32_t kvNumPerLoop = hisparse_detail::A5_S2_TILE;
    const uint32_t scaleNumPerLoop = 1;
    const uint32_t tileSize = hisparse_detail::C8_QUANT_GROUP_SIZE;
    static constexpr bool isKvInt8 = (IsSameType<KV_T, int8_t>::value);
    // tilesize is 128, deal 128 b8 kv, deal 1 fp32 scale
    for (uint16_t j = 0; j < (nopeDim / kvNumPerLoop); j++) {
        __ubuf__ int8_t* ubSrcTemp = ubSrcAddr + j * kvNumPerLoop;
        __ubuf__ float* ubScaleSrcAddrTemp = ubScaleSrcAddr + j * scaleNumPerLoop;
        __ubuf__ Q_T* ubDstAddrTmp = ubDstAddr + j * kvNumPerLoop * blockStride;
        for (uint16_t i = 0; i < static_cast<uint16_t>(dealRowCount); i++) {
            // load scale
            MicroAPI::LoadAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                (MicroAPI::RegTensor<int8_t>&)vKvData0, ubSrcTemp, tileSize / 2);
            MicroAPI::LoadAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                (MicroAPI::RegTensor<int8_t>&)vKvData1, ubSrcTemp, combineDim - tileSize / 2);

            MicroAPI::LoadAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_BRC_B32>(
                (MicroAPI::RegTensor<float>&)vScale0, ubScaleSrcAddrTemp,
                combineDim / hisparse_detail::SCALE_ELEMENT_BYTES);

            if constexpr (isKvInt8) {
                // int8 -> half
                MicroAPI::Cast<half, KV_T, castTraitint8_1>(vCastHalfRes0, vKvData0, int8MaskAll);
                MicroAPI::Cast<half, KV_T, castTraitint8_1>(vCastHalfRes1, vKvData1, int8MaskAll);
                // half -> float
                MicroAPI::Cast<float, half, castTraithalf_1>(vCastFp32Res0, vCastHalfRes0, fp32MaskAll);
                MicroAPI::Cast<float, half, castTraithalf_1>(vCastFp32Res1, vCastHalfRes1, fp32MaskAll);
            } else {
                MicroAPI::Cast<float, KV_T, castTraitFp8_1>(vCastFp32Res0, vKvData0, fp32MaskAll);
                MicroAPI::Cast<float, KV_T, castTraitFp8_1>(vCastFp32Res1, vKvData1, fp32MaskAll);
            }

            MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(vMulRes0, vCastFp32Res0, vScale0, fp32MaskAll);
            MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(vMulRes1, vCastFp32Res1, vScale0, fp32MaskAll);

            MicroAPI::Cast<Q_T, float, castTraitFp8_3>(vCastRes0, vMulRes0, fp32MaskAll);
            MicroAPI::Cast<Q_T, float, castTraitFp8_3>(vCastRes1, vMulRes1, fp32MaskAll);

            MicroAPI::DeInterleave(vCastResPack0, vCastResPack1, vCastRes0, vCastRes1);

            MicroAPI::StoreAlign<Q_T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ubDstAddrTmp, vCastResPack0, blockStride, repeatStride, kvRopeTypeMaskAll);
        }
    }
}

template <typename Q_T, typename KV_T>
__aicore__ inline void AntiquantVFFp8D448(LocalTensor<Q_T>& outputUb,  LocalTensor<KV_T>& inputUb, uint32_t dealRowCount)
{
    __ubuf__ int8_t* ubSrcAddr = (__ubuf__ int8_t*)(inputUb.GetPhyAddr()); // nope改成在左，所以起始位置是0
    __ubuf__ Q_T* ubDstAddr = (__ubuf__ Q_T*)(outputUb.GetPhyAddr());
    __ubuf__ float* ubScaleAddr = (__ubuf__ float*)(inputUb[
        hisparse_detail::ATTENTION_OUTPUT_DIM +
        hisparse_detail::ROPE_DIM * hisparse_detail::QUERY_ELEMENT_BYTES].GetPhyAddr());

    AntiquantVFImplFp8D448<Q_T, KV_T>(ubSrcAddr, ubDstAddr, ubScaleAddr, dealRowCount);
}

// HiSparse stores BF16 RoPE regardless of the query dtype. Convert directly to the NZ tiles.
__simd_vf__ void ConvertPackedRopeToHalf(__ubuf__ half *dst, __ubuf__ bfloat16_t *src, uint32_t rows)
{
    using namespace hisparse_detail;
    constexpr uint32_t srcStride = ALIGNED_KV_ROW_BYTES / sizeof(bfloat16_t);
    constexpr uint32_t nzBlockStride = SOURCE_GATHER_ROWS + 1;
    auto computeMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    uint32_t count = ROPE_DIM;
    auto storeMask = MicroAPI::UpdateMask<half>(count);
    for (uint32_t row = 0; row < rows; ++row) {
        MicroAPI::RegTensor<bfloat16_t> input;
        MicroAPI::RegTensor<float> fp32;
        MicroAPI::RegTensor<half> result, packed, unused;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(input, src + row * srcStride);
        MicroAPI::Cast<float, bfloat16_t, castTraitFp8_1>(fp32, input, computeMask);
        MicroAPI::Cast<half, float, castTraitFp8_3>(result, fp32, computeMask);
        // Cast puts the 64 half values in the even lanes. Store only those packed lanes.
        MicroAPI::DeInterleave(packed, unused, result, result);
        MicroAPI::StoreAlign<half, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            dst, packed, nzBlockStride, 1, storeMask);
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::DequantKv(LocalTensor<Q_T> antiKvTensorAsB16,
    LocalTensor<uint8_t> srcTensor, int64_t dealRow, ConstInfo &constInfo)
{
    // The source row contains C8 latent data, RoPE, quantization scales and alignment padding.
    auto fp8Tensor = srcTensor.template ReinterpretCast<KV_T>();
    AntiquantVFFp8D448<Q_T, KV_T>(antiKvTensorAsB16, fp8Tensor, dealRow);

    auto ropeBytes = srcTensor[constInfo.dSizeNope];
    auto ropeNz = antiKvTensorAsB16[constInfo.dSizeNope *
        (hisparse_detail::SOURCE_GATHER_ROWS + 1)];
    if constexpr (IsSameType<Q_T, half>::value) {
        ConvertPackedRopeToHalf(reinterpret_cast<__ubuf__ half *>(ropeNz.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t *>(ropeBytes.GetPhyAddr()), dealRow);
    } else {
        auto rope = ropeBytes.template ReinterpretCast<Q_T>();
        Copy(ropeNz, rope, constInfo.dSizeRope, static_cast<uint8_t>(dealRow),
            {hisparse_detail::SOURCE_GATHER_ROWS + 1, 1, 1,
                hisparse_detail::ALIGNED_KV_ROW_BYTES /
                    hisparse_detail::DATA_BLOCK_BYTES});
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CopyOutKvUb2L1(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    LocalTensor<Q_T> antiKvTensorAsB16, int64_t dealRow, int64_t s2StartIdx,
    const RunInfo &runInfo, ConstInfo &constInfo)
{
    constexpr uint64_t blockElementNum = hisparse_detail::DATA_BLOCK_BYTES /
        hisparse_detail::QUERY_ELEMENT_BYTES;
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = (constInfo.dSizeNope + constInfo.dSizeRope) / blockElementNum;
    dataCopyParams.blockLen = dealRow;
    dataCopyParams.srcGap = blockElementNum + 1 - dealRow;
    dataCopyParams.dstGap = Align16Func(runInfo.s2RealSize) - dealRow;

    LocalTensor<Q_T> dst = outputL1.GetTensor<Q_T>();
    DataCopy(dst[s2StartIdx * blockElementNum], antiKvTensorAsB16, dataCopyParams);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CopyOutKvUb2Gm(
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm, LocalTensor<Q_T> antiKvTensorAsB16,
    int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    GlobalTensor<Q_T> v0ResGmTensor = v0ResGm.template GetTensor<Q_T>();
    constexpr uint64_t blockElementNum = hisparse_detail::DATA_BLOCK_BYTES /
        hisparse_detail::QUERY_ELEMENT_BYTES;
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = (constInfo.dSizeNope + constInfo.dSizeRope) / blockElementNum;
    dataCopyParams.blockLen = dealRow;
    dataCopyParams.srcGap = blockElementNum + 1 - dealRow;
    dataCopyParams.dstGap = Align16Func(runInfo.s2RealSize) - dealRow;
    DataCopy(v0ResGmTensor[s2StartIdx * blockElementNum], antiKvTensorAsB16, dataCopyParams);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CalSparseCalSize(const RunInfo &runInfo, ConstInfo &constInfo)
{
    if constexpr (IS_SPLIT_G) {
        uint32_t aicIdx = constInfo.aivIdx >> 1U;
        uint32_t v0S2SizeFirstCore = CeilDiv(runInfo.s2RealSize, 2);
        uint32_t v0S2SizeSecondCore = runInfo.s2RealSize - v0S2SizeFirstCore;
        if (aicIdx % 2U == 0) {
            if (GetSubBlockIdx() == 0) {
                qsfaSparseCalSize = CeilDiv(v0S2SizeFirstCore, 2); // 2: Vector split size for first core (first half)
                sparseS2Start = 0;
            } else {
                // 2: Vector split size for first core (second half)
                qsfaSparseCalSize = v0S2SizeFirstCore - CeilDiv(v0S2SizeFirstCore, 2);
                sparseS2Start = CeilDiv(v0S2SizeFirstCore, 2); // 2: Start offset for second half of first core
            }
        } else {
            if (GetSubBlockIdx() == 0) {
                qsfaSparseCalSize = CeilDiv(v0S2SizeSecondCore, 2); // 2: Same as above
                sparseS2Start = v0S2SizeFirstCore;
            } else {
                qsfaSparseCalSize = v0S2SizeSecondCore - CeilDiv(v0S2SizeSecondCore, 2); // 2: Same as above
                sparseS2Start = v0S2SizeFirstCore + CeilDiv(v0S2SizeSecondCore, 2); // 2: Same as above
            }
        }
        sparseS2End = sparseS2Start + qsfaSparseCalSize;
    } else {
        int64_t s2PerVecLoop = 2LL;
        int64_t vecNum = 2LL;
        int64_t s2Loops = CeilDiv(CeilDiv(runInfo.s2RealSize, vecNum), s2PerVecLoop);
        const int64_t midpoint = Min(static_cast<int64_t>(runInfo.s2RealSize), s2Loops * s2PerVecLoop);
        sparseS2Start = GetSubBlockIdx() == 0 ? 0 : midpoint;
        sparseS2End = GetSubBlockIdx() == 0 ? midpoint : runInfo.s2RealSize;
        qsfaSparseCalSize = sparseS2End - sparseS2Start;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::ProcessVec0(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
    const RunInfo &runInfo, ConstInfo &constInfo)
{
    PrepareQuery(runInfo, constInfo);
    outputL1.WaitCrossCore(); // 核间同步

    CalSparseCalSize(runInfo, constInfo);
    ProcessSparseKv(outputL1, v0ResGm, runInfo, constInfo);

    if constexpr (IS_SPLIT_G) {
        CrossCoreSetFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15); // 15: 跨核同步标志位值
        CrossCoreWaitFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15); // 15: 跨核同步标志位值
    }

    outputL1.SetCrossCore(); // 核间同步
    if constexpr (IS_SPLIT_G) {
        v0ResGm.SetCrossCore();
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::ProcessSparseKv(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm, const RunInfo &runInfo, ConstInfo &constInfo)
{
    if (qsfaSparseCalSize == 0) {
        return;
    }
    const auto gather = hisparse_detail::PlanGatherBlock(runInfo.boIdx,
        runInfo.s2LoopCount * constInfo.s2BaseSize, sparseS2Start, qsfaSparseCalSize, queryMisses, runInfo.s2EndIdx);
    if (gather.hasMiss) {
        ProcessSourceAwareKv(outputL1, v0ResGm, runInfo, constInfo, gather.indexBase);
        return;
    }
    // Pure HBM slices retain the paired copy where both addresses can share a DMA.
    for (int64_t first = sparseS2Start; first < sparseS2End;
        first += hisparse_detail::SOURCE_GATHER_ROWS) {
        const int64_t dealRow = Min(static_cast<int64_t>(hisparse_detail::SOURCE_GATHER_ROWS),
            sparseS2End - first);
        LocalTensor<uint8_t> kvInUb = stage0InQue.AllocTensor<uint8_t>();
        for (int64_t j = 0; j < dealRow; j += 2) {
            const uint32_t index = gather.indexBase + first + j;
            const auto firstOffset = AttentionOffset(index);
            const auto secondOffset = j + 1 < dealRow ? AttentionOffset(index + 1) : -1;
            ASSERT(j + 1 == dealRow || secondOffset >= 0);
            CopyInKvPair(kvInUb, j, firstOffset, secondOffset);
        }
        stage0InQue.EnQue(kvInUb);
        kvInUb = stage0InQue.DeQue<uint8_t>();

        // 2、dequant by vf
        LocalTensor<Q_T> kvDequantOutUb = stage0OutQue.AllocTensor<Q_T>();
        DequantKv(kvDequantOutUb, kvInUb, dealRow, constInfo);
        stage0InQue.FreeTensor(kvInUb);
        stage0OutQue.EnQue(kvDequantOutUb);
        kvDequantOutUb = stage0OutQue.DeQue<Q_T>();

        // 3、copy kv out, ub -> l1
        if constexpr (IS_SPLIT_G) {
            CopyOutKvUb2Gm(v0ResGm, kvDequantOutUb, dealRow, first, runInfo, constInfo);
        } else {
            CopyOutKvUb2L1(outputL1, kvDequantOutUb, dealRow, first, runInfo, constInfo);
        }
        stage0OutQue.FreeTensor(kvDequantOutUb);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::ProcessVec1(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    bmm1ResBuf.WaitCrossCore();

    // With one head, the second AIV has no rows but still owns both handshakes.
    if (unlikely(runInfo.halfMRealSize == 0)) {
        bmm1ResBuf.SetCrossCore();
        outputBuf.SetCrossCore();
        return;
    }

    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> qsfaExpUb = this->softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
    int64_t stage1Offset = runInfo.taskIdMod2;
    auto stage1CastTensor = this->stage1OutQue[stage1Offset].template AllocTensor<Q_T>();

    LocalTensor<T> apiTmpBuffer = this->commonTBuf.template Get<T>();
    LocalTensor<T> mmRes = bmm1ResBuf.template GetTensor<T>();

    ProcessVec1SoftmaxDispatchQSFA(stage1CastTensor, mmRes, sumUb, maxUb, apiTmpBuffer, runInfo, constInfo);

    bmm1ResBuf.SetCrossCore();
    // ===================DataCopy to L1 ====================
    this->stage1OutQue[stage1Offset].template EnQue(stage1CastTensor);
    this->stage1OutQue[stage1Offset].template DeQue<Q_T>();

    LocalTensor<Q_T> mm2AL1Tensor =
        outputBuf.GetTensor<Q_T>(s2BaseSize * constInfo.dSizeV);

    DataCopy(mm2AL1Tensor[constInfo.subBlockIdx * (BLOCK_BYTE / sizeof(Q_T)) * (runInfo.mRealSize - runInfo.halfMRealSize)],
        stage1CastTensor, {s2BaseSize /
            (hisparse_detail::DATA_BLOCK_BYTES /
                hisparse_detail::QUERY_ELEMENT_BYTES),
            (uint16_t)runInfo.halfMRealSize,
            (uint16_t)(vec1Srcstride - runInfo.halfMRealSize),
            (uint16_t)(Align16Func(runInfo.mRealSize) - runInfo.halfMRealSize)});

    this->stage1OutQue[stage1Offset].template FreeTensor(stage1CastTensor);

    outputBuf.SetCrossCore();
    if (runInfo.s2LoopCount != 0) {
        SFAUpdateExpSumAndExpMax<T>(sumUb, maxUb, qsfaExpUb, sumUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::ProcessVec1SoftmaxDispatchQSFA(
    LocalTensor<Q_T> &stage1CastTensor, LocalTensor<T> &mmRes, LocalTensor<float> &sumUb,
    LocalTensor<float> &maxUb, LocalTensor<T> &apiTmpBuffer, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    if (runInfo.s2LoopCount == 0) {
        if (likely(runInfo.s2RealSize == s2BaseSize)) {
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::EQ_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize <= s1BaseSize) {
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize < s2BaseSize) {
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        }
    } else {
        if (likely(runInfo.s2RealSize == s2BaseSize)) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::EQ_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize <= s1BaseSize) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize < s2BaseSize) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::ProcessVec2(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm2ResBuf, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    bmm2ResBuf.WaitCrossCore();

    if (unlikely(runInfo.vec2MBaseSize == 0)) {
        bmm2ResBuf.SetCrossCore();
        return;
    }
    runInfo.vec2MRealSize = runInfo.vec2MBaseSize;
    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    int64_t qsfaVec2CalcSize = runInfo.vec2MRealSize * qsfaDTemplateAlign64;

    LocalTensor<T> vec2ResUb = this->stage2OutBuf.template Get<T>();
    LocalTensor<T> mmRes = bmm2ResBuf.template GetTensor<T>();

    WaitFlag<HardEvent::MTE3_V>(mte3ToVId[0]);
    if (unlikely(runInfo.s2LoopCount == 0)) {
        DataCopy(vec2ResUb, mmRes, qsfaVec2CalcSize);
    } else {
        LocalTensor<T> qsfaExpUb = softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
        if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
            FlashUpdateNew<T, Q_T, OUTPUT_T, qsfaDTemplateAlign64, false, false>(
                vec2ResUb, mmRes, vec2ResUb, qsfaExpUb, qsfaExpUb, runInfo.vec2MRealSize,
                qsfaDTemplateAlign64, 1.0, 1.0);
        } else {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            FlashUpdateLastNew<T, Q_T, OUTPUT_T, qsfaDTemplateAlign64, false, false>(
                vec2ResUb, mmRes, vec2ResUb, qsfaExpUb, qsfaExpUb, sumUb, runInfo.vec2MRealSize,
                qsfaDTemplateAlign64, 1.0, 1.0);
        }
    }

    bmm2ResBuf.SetCrossCore();
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        if (unlikely(runInfo.s2LoopCount == 0)) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            LastDivNew<T, Q_T, OUTPUT_T, qsfaDTemplateAlign64, false>(
                vec2ResUb, vec2ResUb, sumUb, runInfo.vec2MRealSize, qsfaDTemplateAlign64, 1.0);
        }

        this->CopyOutAttentionOut(runInfo, constInfo, vec2ResUb, 0, qsfaVec2CalcSize);
    }
    SetFlag<HardEvent::MTE3_V>(mte3ToVId[0]);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename VEC2_RES_T>
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::Bmm2DataCopyOut (RunInfo &runInfo, ConstInfo &constInfo,
    LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t qsfaVec2CalcSize)
{
    LocalTensor<OUTPUT_T> attenOut;
    int64_t dSizeAligned64 = (int64_t)qsfaDTemplateAlign64;

    attenOut.SetAddr(vec2ResUb.address_);
    Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, qsfaVec2CalcSize);
    SetFlag<HardEvent::V_MTE3>(vToMte3Id[0]);
    WaitFlag<HardEvent::V_MTE3>(vToMte3Id[0]);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockLen = constInfo.dSizeV * sizeof(OUTPUT_T);
    dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 4; // 以32B为单位偏移，bf16类型即偏移16个数，右移4
    dataCopyParams.dstStride = constInfo.attentionOutStride;
    dataCopyParams.blockCount = runInfo.vec2MRealSize;

    DataCopyPad(this->attentionOutGm[runInfo.attentionOutOffset], attenOut, dataCopyParams);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename VEC2_RES_T>
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CopyOutAttentionOut(
    RunInfo &runInfo, ConstInfo &constInfo, LocalTensor<VEC2_RES_T> &vec2ResUb,
    int64_t vec2S1Idx, int64_t qsfaVec2CalcSize)
{
    this->Bmm2DataCopyOut(runInfo, constInfo, vec2ResUb, vec2S1Idx, qsfaVec2CalcSize);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::InitOutputSingleCore(ConstInfo &constInfo)
{
    uint32_t coreNum = GetBlockNum();
    uint64_t totalOutputSize = 0;

    // n2 = 1, n1 = gn2 = gSize
    if constexpr (LAYOUT_T == QSFA_LAYOUT::BSND) {
        totalOutputSize = constInfo.bSize * constInfo.gSize * constInfo.s1Size * constInfo.dSizeV;
    } else if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        totalOutputSize = constInfo.s1Size * constInfo.gSize * constInfo.dSizeV;
    }

    if (coreNum != 0) {
        constexpr uint64_t align = hisparse_detail::DATA_BLOCK_BYTES / sizeof(OUTPUT_T);
        const uint64_t lanes = CV_RATIO * coreNum;
        const uint64_t perCore = (totalOutputSize + lanes * align - 1) / (lanes * align) * align;
        const uint64_t start = constInfo.aivIdx * perCore;
        if (start < totalOutputSize) {
            matmul::InitOutput<OUTPUT_T>(this->attentionOutGm[start], Min(perCore, totalOutputSize - start), 0);
        }
    }
    SyncAll();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::CleanOutput(__gm__ uint8_t *attentionOut, ConstInfo &constInfo)
{
    if ASCEND_IS_AIV {
        this->attentionOutGm.SetGlobalBuffer((__gm__ OUTPUT_T *)attentionOut);
        if (constInfo.needInit == 1) {
            InitOutputSingleCore(constInfo);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::InitGlobalBuffer(GM_ADDR cache,
GM_ADDR dstSlots, GM_ADDR hotTable)
{
    keyGm.SetGlobalBuffer(cache);
    dstSlotsGm.SetGlobalBuffer((__gm__ int32_t *)dstSlots);
    hotTableGm.SetGlobalBuffer((__gm__ int32_t *)hotTable);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::SoftmaxInitBuffer()
{
    constexpr uint32_t softmaxBufSize = 256; // VF单次操作256Byte
    tPipe->InitBuffer(softmaxSumBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxSumBuf[1], softmaxBufSize);
    tPipe->InitBuffer(softmaxMaxBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxMaxBuf[1], softmaxBufSize);
    tPipe->InitBuffer(softmaxExpBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxExpBuf[1], softmaxBufSize);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo)
{
    // ub buffer
    SoftmaxInitBuffer();

    tPipe->InitBuffer(commonTBuf, 512); // commonTBuf内存申请512B
    tPipe->InitBuffer(missPrefetchBuf, hisparse_detail::MISS_PREFETCH_ROWS *
        hisparse_detail::ALIGNED_KV_ROW_BYTES);
    tPipe->InitBuffer(stage0InQue, hisparse_detail::SOURCE_GATHER_BUFFER_COUNT,
        dVTemplateTypeInput * hisparse_detail::SOURCE_GATHER_ROWS);
    tPipe->InitBuffer(stage0OutQue, hisparse_detail::SOURCE_GATHER_BUFFER_COUNT,
        hisparse_detail::QUERY_DIM *
        (hisparse_detail::SOURCE_GATHER_ROWS + 1) * sizeof(Q_T));

    tPipe->InitBuffer(stage1OutQue[0], 1, vec1Srcstride * s2BaseSize * sizeof(Q_T));
    tPipe->InitBuffer(stage1OutQue[1], 1, vec1Srcstride * s2BaseSize * sizeof(Q_T));
    tPipe->InitBuffer(stage2OutBuf, (s1BaseSize / CV_RATIO) * qsfaDTemplateAlign64 * sizeof(T));

    mte3ToVId[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    mte3ToVId[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();

    vToMte3Id[0] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    vToMte3Id[1] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    SetFlag<HardEvent::MTE3_V>(mte3ToVId[0]);
    SetFlag<HardEvent::MTE3_V>(mte3ToVId[1]);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::InitCubeVecSharedParams(
    CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx)
{
    auto &sparseAttnSharedkvBaseParams = this->tilingData->baseParams;
    sharedParams.bSize = sparseAttnSharedkvBaseParams.batchSize;
    sharedParams.n2Size = 1;
    sharedParams.s1Size = sparseAttnSharedkvBaseParams.qSeqSize;
    sharedParams.s2Size = sparseAttnSharedkvBaseParams.seqSize;
    sharedParams.gSize = sparseAttnSharedkvBaseParams.nNumOfQInOneGroup;

    sharedParams.sparseBlockCount = sparseAttnSharedkvBaseParams.sparseBlockCount;
    sharedParams.oriMaskMode = sparseAttnSharedkvBaseParams.sparseMode;
    sharedParams.layoutType = sparseAttnSharedkvBaseParams.outputLayout;
    sharedParams.dSizeRope = hisparse_detail::ROPE_DIM;
    sharedParams.softmaxScale = sparseAttnSharedkvBaseParams.scaleValue;
    sharedParams.dSize = hisparse_detail::QUERY_DIM;
    sharedParams.dSizeVInput = sparseAttnSharedkvBaseParams.dSizeVInput;
    sharedParams.tileSize = hisparse_detail::C8_QUANT_GROUP_SIZE;
    sharedParams.usedCoreNum = this->tilingData->singleCoreParams.usedCoreNum;
    if constexpr (isPa) {
        sharedParams.oriMaxBlockNumPerBatch = sparseAttnSharedkvBaseParams.maxBlockNumPerBatch;
    }

    sharedParams.isActualSeqLengthsNull = sparseAttnSharedkvBaseParams.isActualLenDimsNull;
    sharedParams.isActualSeqLengthsKVNull = sparseAttnSharedkvBaseParams.isActualLenDimsKVNull;

    ComputeNeedInitQSFA(sharedParams);

    if ASCEND_IS_AIV {
        if (subBlockIdx == 0) {
            auto qsfaTempTilingSSbuf = reinterpret_cast<__ssbuf__ uint32_t*>(0); // 从ssbuf的0地址开始拷贝
            auto tempTiling = reinterpret_cast<uint32_t *>(&sharedParams);

            #pragma unroll
            for (int i = 0; i < sizeof(CVSharedParams) / sizeof(uint32_t); ++i, ++qsfaTempTilingSSbuf, ++tempTiling) {
                *qsfaTempTilingSSbuf = *tempTiling;
            }

            CrossCoreSetFlag<SYNC_MODE, PIPE_S>(15);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::ComputeNeedInitQSFA(
    CVSharedParams &sharedParams) const
{
    sharedParams.needInit = 0;
    for (uint32_t t = 0; t < sharedParams.s1Size; ++t) {
        if (sourcesGm.GetValue(static_cast<uint64_t>(t) * sharedParams.sparseBlockCount) < 0) {
            sharedParams.needInit = 1;
            break;
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void QSFAVectorService<TEMPLATE_ARGS>::GetExtremeValue(
    T &negativeScalar)
{
    uint32_t tmp1 = NEGATIVE_MIN_VALUE_FP32;
    negativeScalar = *((float *)&tmp1);
}

#include "hisparse_source_gather.h"

TEMPLATES_DEF class QSFAVectorServiceDummy {
public:
    __aicore__ inline QSFAVectorServiceDummy() {};
    __aicore__ inline void CleanOutput(__gm__ uint8_t *attentionOut, ConstInfo &constInfo) {}
    __aicore__ inline void InitGlobalBuffer(GM_ADDR cache, GM_ADDR dstSlots, GM_ADDR hotTable) {}
    __aicore__ inline void InitVecBlock(TPipe *pipe, const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingDataMla *__restrict tiling,
        CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx, __gm__ uint8_t *actualSeqLengthsQ,
        GM_ADDR srcIds) {};
    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo) {}

    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
        Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf,
        RunInfo &runInfo,
        ConstInfo &constInfo) {}
    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void ProcessVec2(mm2ResPos &bmm2ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}
};
}
#endif // HISPARSE_QUANT_SFA_SERVICE_VECTOR_MLA_H
