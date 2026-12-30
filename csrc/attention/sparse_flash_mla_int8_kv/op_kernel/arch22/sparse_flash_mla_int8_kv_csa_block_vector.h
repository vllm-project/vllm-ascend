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
 * \file sparse_flash_mla_int8_kv_csa_block_vector.h
 * \brief
 */
#ifndef SPARSE_FLASH_MLA_INT8_KV_CSA_BLOCK_VECTOR_H
#define SPARSE_FLASH_MLA_INT8_KV_CSA_BLOCK_VECTOR_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_mla_int8_kv_common_arch22.h"

namespace SMLAInt8KvKernel {
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

template <typename SMLAT>
class SMLAVectorBlock {
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using KV_T = typename SMLAT::kvType;
    using OUT_T = typename SMLAT::outputType;
    using UPDATE_T = T;
    using SINKS_T = T;
    using MM1_OUT_T = float;
    using MM2_OUT_T = float;

    __aicore__ inline SMLAVectorBlock(){};
    __aicore__ inline void ProcessVec0L(const RunInfo &runInfo);
    __aicore__ inline void ProcessVec1L(const RunInfo &info);
    __aicore__ inline void ProcessVec2L(const RunInfo &info);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct ConstInfo &constInfo,
                                      const SparseFlashMlaInt8KvTilingData *__restrict tilingData);
    __aicore__ inline void InitVec0GlobalTensor(const GlobalTensor<KV_T> &kvMergeGm, const GlobalTensor<KV_T> &oriKvGm,
                                                const GlobalTensor<KV_T> &cmpKvGm,
                                                const GlobalTensor<int32_t> &oriBlockTableGm,
                                                const GlobalTensor<int32_t> &cmpBlockTableGm);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
                                                GlobalTensor<int32_t> actualSeqLengthsQGm,
                                                GlobalTensor<int32_t> actualSeqLengthsKVGm,
                                                GlobalTensor<int32_t> topKGm, GlobalTensor<T> sinksGm,
                                                GlobalTensor<T> softmaxLseGm);
    __aicore__ inline void InitVec2GlobalTensor(GlobalTensor<T> accumOutGm, GlobalTensor<UPDATE_T> vec2ResGm,
                                                GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void CopySinksIn();
    __aicore__ inline void SliceAndContactSinksValue(uint32_t nIdx, uint32_t dealRowCount);
    __aicore__ inline void InitSoftmaxDefaultBuffer();
    // ================================Base Vector==========================================
    __aicore__ inline void RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    // ================================Vector0==========================================
    template <bool USE_PHYSICAL_CACHE>
    __aicore__ inline void ProcessVec0LImpl(const RunInfo &runInfo, int64_t s2GmStartOffset, int64_t s2GmLimit);
    __aicore__ inline bool PrepareVec0AddressCache(int64_t topkGmBaseOffset, const RunInfo &runInfo);
    __aicore__ inline void CopyInKvFromPhysicalCache(int64_t &mte2Size, int64_t mte3Size,
                                                  int64_t mergeMte3Idx, int64_t cacheIdx0, int64_t cacheIdx1);
    __aicore__ inline int64_t GetKeyGmOffset(int64_t realS2Idx, const RunInfo &runInfo, int64_t s2IdLimit);
    __aicore__ inline void GetRealS2Idx(int64_t s2GmOffset, int64_t &realS2Idx, int64_t topkGmBaseOffset,
                                        const RunInfo &runInfo);
    __aicore__ inline void CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx1,
                                    int64_t realS2Idx2, const RunInfo &runInfo);
    __aicore__ inline void CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size, int64_t s2StartGmOffset,
                                             int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline void CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx, int64_t realS2Idx,
                                          int64_t keyBNBOffset, int64_t s2IdLimit, const RunInfo &runInfo);
    struct PackedBatch {
        uint32_t bank;
        uint32_t rows;
        int64_t dstRow;
    };
    __aicore__ inline void CopyPackedPair(PackedBatch &batch, int64_t first, int64_t second);
    __aicore__ inline bool PackedIdsInRange(const LocalTensor<int32_t> &ids, const LocalTensor<float> &work,
                                            int64_t limit);
    __aicore__ inline bool PreparePackedAddresses(const RunInfo &info, int64_t firstIndex);
    template <bool VECTOR_ADDRESS>
    __aicore__ inline void ProcessPackedGather(const RunInfo &info, int64_t topkBase, int64_t begin, int64_t end);
    __aicore__ inline void FinishPackedBatch(const PackedBatch &batch, const RunInfo &info);
    __aicore__ inline void WriteGatheredRows(int64_t bank, int64_t dstRow, int64_t rows, const RunInfo &info);
    __aicore__ inline void UnpackInt8Rows(int64_t bank, int64_t count);
    // ================================Vector1==========================================
    __aicore__ inline void ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount, uint32_t loopId);
    __aicore__ inline void SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                 LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
                                                 uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                 uint32_t actualColumnCount);

    __aicore__ inline void ElewiseCompute(const RunInfo &info, const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                          uint32_t columnCount);
    __aicore__ inline void ProcessLse(const RunInfo &info, const MSplitInfo &mSplitInfo);
    // ================================Vecotr2==========================================
    __aicore__ inline void ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t mStartRow,
                                            uint32_t mDealSize);
    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb, uint32_t wsMStart,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                          uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                              uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                             uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline uint64_t CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx);

    // BLOCK和REPEAT的字节数
    static constexpr uint64_t BYTE_BLOCK = 32UL;
    static constexpr uint32_t REPEAT_BLOCK_BYTE = 256U;
    // BLOCK和REPEAT的FP32元素数
    static constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(float);
    static constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
    // repeat stride不能超过256
    static constexpr uint32_t REPEATE_STRIDE_UP_BOUND = 256;

private:
    static constexpr bool PAGE_ATTENTION = SMLAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SMLAT::templateMode;
    static constexpr bool FLASH_DECODE = SMLAT::flashDecode;
    static constexpr SMLA_LAYOUT LAYOUT_T = SMLAT::layout;
    static constexpr SMLA_LAYOUT KV_LAYOUT_T = SMLAT::kvLayout;
    static constexpr bool HEAD_RATIO_ONE = SMLAT::headRatioOne;
    static constexpr bool IS_VEC_S2PHYADDR = SMLAT::isVecS2PhyAddr;

    static constexpr uint64_t MERGE_CACHE_GM_BUF_NUM = 3;
    static constexpr uint64_t SYNC_INPUT_BUF1_FLAG = 2;
    static constexpr uint64_t SYNC_INPUT_BUF1_PONG_FLAG = 3;
    static constexpr uint64_t SYNC_INPUT_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_INPUT_BUF2_PONG_FLAG = 5;
    static constexpr uint64_t SYNC_OUTPUT_BUF1_FLAG = 4;
    static constexpr uint64_t SYNC_OUTPUT_BUF2_FLAG = 5;
    static constexpr uint64_t SYNC_SINKS_BUF_FLAG = 6;
    static constexpr uint64_t SYNC_INPUT_V0BUF_FLAG = 7;
    // The two event IDs are independent in each producer/consumer direction.
    static constexpr uint64_t PACKED_BANK_EVENT = 6;
    static constexpr uint32_t INPUT1_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t INPUT2_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_16K;
    static constexpr uint32_t KV_DIM = 512;
    static constexpr uint32_t GROUP_WIDTH = 64;
    static constexpr uint32_t GROUP_COUNT = KV_DIM / GROUP_WIDTH;
    static constexpr uint32_t PACKED_BYTES = 544;
    static constexpr uint32_t PACKED_BATCH_ROWS = 8;
    static constexpr uint32_t PACKED_TABLE_CAPACITY = 2048;
    static constexpr uint32_t PACKED_ROWS_PER_AIV = 256;
    static constexpr uint32_t V0_VEC2_TEMP_OFFSET = 384U * sizeof(T);
    static constexpr uint32_t RAW_OFFSET = PACKED_BATCH_ROWS * KV_DIM * sizeof(KV_T);
    static constexpr uint32_t FLOAT_BATCH_SIZE = PACKED_BATCH_ROWS * KV_DIM;
    static_assert(RAW_OFFSET + PACKED_BATCH_ROWS * PACKED_BYTES <= INPUT2_BUFFER_OFFSET);
    static_assert(FLOAT_BATCH_SIZE * sizeof(float) + PACKED_BATCH_ROWS * GROUP_COUNT * BYTE_BLOCK <=
                  ConstInfo::BUFFER_SIZE_BYTE_32K);
    static constexpr uint32_t SOFTMAX_TMP_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_1K;
    static constexpr uint32_t BASE_BLOCK_MAX_ELEMENT_NUM = ConstInfo::BUFFER_SIZE_BYTE_32K / sizeof(T); // 32768/4=8096
    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T);                               // 32/4=8
    static constexpr uint32_t MAX_N1_SIZE = 128U;
    static constexpr uint32_t V0_CACHE_MAX_BLOCK_NUM = 1024U;
    static constexpr uint32_t V0_CACHE_MAX_TOPK_NUM = 512U;
    static constexpr uint32_t V0_CACHE_TOPK_PER_AIV = V0_CACHE_MAX_TOPK_NUM / 2U;
    static constexpr T SOFTMAX_MIN_NUM = -2e38;
    static constexpr SINKS_T R0 = 1.0f;

    const SparseFlashMlaInt8KvTilingData *__restrict tilingData;

    bool packedInt8 = false;
    uint32_t pingpongFlag = 0U;
    ConstInfo constInfo = {};

    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;
    GlobalTensor<T> sinksGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<UPDATE_T> vec2ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<T> softmaxLseGm;

    GlobalTensor<int32_t> blkTableGm_;
    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<KV_T> keyGm_;
    GlobalTensor<int32_t> topkGm_;
    GlobalTensor<KV_T> oriKvGm_;
    GlobalTensor<KV_T> cmpKvGm_;
    GlobalTensor<int8_t> packedCmpGm_;
    GlobalTensor<int32_t> oriBlockTableGm_;
    GlobalTensor<int32_t> cmpBlockTableGm_;

    // ================================Local Buffer区====================================
    TBuf<> inputBuff1;  // 32K
    TBuf<> inputBuff2;  // 16K
    TBuf<> outputBuff1; // 32K
    TBuf<> outputBuff2; // 32K

    TBuf<> tmpBuff1;        // 32K
    TBuf<> v0ValidSizeBuff; // 8K

    TBuf<> sinksBuff;     // 1K
    TBuf<> sinksBrcbBuff; // 12K
    TBuf<> v0PhysicalCacheBuff;

    TBuf<> softmaxMaxBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxExpBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxSumBuff;        // PRE_LOAD_NUM * 2K
    TBuf<> softmaxMaxDefaultBuff; // 2K
    TBuf<> softmaxSumDefaultBuff; // 2K

    LocalTensor<T> softmaxMaxDefaultUb;
    LocalTensor<T> softmaxSumDefaultUb;

    LocalTensor<T> softmaxMaxUb;
    LocalTensor<T> softmaxSumUb;
    LocalTensor<T> softmaxExpUb;
    LocalTensor<KV_T> kvMergUb_;
    LocalTensor<int32_t> v0ValidSizeUb_;
    LocalTensor<SINKS_T> sinksUb;
    LocalTensor<SINKS_T> sinksBrcbUb;

    LocalTensor<int32_t> v0PhysicalCacheUb_;
    int64_t v0CachedTopkBase_ = -1;
    bool v0PhysicalCacheValid_ = false;
    int32_t shiftRightNum_ = 0;
    uint32_t mergeMte3Idx = 0;
};

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(inputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K * 2); // 2:pingpong
    pipe->InitBuffer(inputBuff2, ConstInfo::BUFFER_SIZE_BYTE_16K * 2); // 2:pingpong
    pipe->InitBuffer(outputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    if (constInfo.returnSoftmaxLse) {
        pipe->InitBuffer(outputBuff2, ConstInfo::BUFFER_SIZE_BYTE_1K);
    }

    pipe->InitBuffer(tmpBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(v0ValidSizeBuff, ConstInfo::BUFFER_SIZE_BYTE_8K);

    // M_MAX = 512/2vector = 256, 256 * sizeof(T) * N_Buffer

    pipe->InitBuffer(softmaxMaxBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxExpBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);
    pipe->InitBuffer(softmaxSumDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);

    pipe->InitBuffer(sinksBuff, MAX_N1_SIZE * sizeof(SINKS_T));
    // 分配256+N1大小内存，其中256是m轴VEC最大切块
    pipe->InitBuffer(sinksBrcbBuff, MAX_N1_SIZE * sizeof(SINKS_T) * BLOCK_ELEMENT_NUM * 3U);

    if constexpr (IS_VEC_S2PHYADDR) {
        shiftRightNum_ = 0;
        for (uint64_t blockSize = constInfo.paCmpBlockSize; blockSize > 1U; blockSize >>= 1U) {
            ++shiftRightNum_;
        }
        pipe->InitBuffer(v0PhysicalCacheBuff, V0_CACHE_TOPK_PER_AIV * sizeof(int32_t));
        v0PhysicalCacheUb_ = v0PhysicalCacheBuff.Get<int32_t>();
    }

    softmaxMaxUb = softmaxMaxBuff.Get<T>();
    softmaxSumUb = softmaxSumBuff.Get<T>();
    softmaxExpUb = softmaxExpBuff.Get<T>();

    softmaxMaxDefaultUb = softmaxMaxDefaultBuff.Get<T>();
    softmaxSumDefaultUb = softmaxSumDefaultBuff.Get<T>();

    kvMergUb_ = inputBuff2.Get<KV_T>();

    v0ValidSizeUb_ = v0ValidSizeBuff.Get<int32_t>();

    sinksUb = sinksBuff.Get<SINKS_T>();
    sinksBrcbUb = sinksBrcbBuff.Get<SINKS_T>();
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::InitParams(const struct ConstInfo &constInfo,
                                                          const SparseFlashMlaInt8KvTilingData *__restrict tilingData)
{
    this->constInfo = constInfo;
    this->tilingData = tilingData;
    packedInt8 = tilingData->cmpParams.cmpPackedInt8;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::InitVec0GlobalTensor(const GlobalTensor<KV_T> &kvMergeGm,
                                                                    const GlobalTensor<KV_T> &oriKvGm,
                                                                    const GlobalTensor<KV_T> &cmpKvGm,
                                                                    const GlobalTensor<int32_t> &oriBlockTableGm,
                                                                    const GlobalTensor<int32_t> &cmpBlockTableGm)
{
    this->kvMergeGm_ = kvMergeGm;
    this->oriKvGm_ = oriKvGm;
    this->cmpKvGm_ = cmpKvGm;
    if (packedInt8) {
        packedCmpGm_.SetGlobalBuffer((__gm__ int8_t *)cmpKvGm.GetPhyAddr());
    }
    this->oriBlockTableGm_ = oriBlockTableGm;
    this->cmpBlockTableGm_ = cmpBlockTableGm;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::InitVec1GlobalTensor(
    GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm, GlobalTensor<int32_t> actualSeqLengthsQGm,
    GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<int32_t> topKGm, GlobalTensor<SINKS_T> sinksGm,
    GlobalTensor<T> softmaxLseGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->actualSeqLengthsQGm = actualSeqLengthsQGm;
    this->actualSeqLengthsKVGm = actualSeqLengthsKVGm;
    this->topkGm_ = topKGm;
    this->sinksGm = sinksGm;
    this->softmaxLseGm = softmaxLseGm;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::InitVec2GlobalTensor(GlobalTensor<T> accumOutGm,
                                                                    GlobalTensor<UPDATE_T> vec2ResGm,
                                                                    GlobalTensor<MM2_OUT_T> mm2ResGm,
                                                                    GlobalTensor<OUT_T> attentionOutGm)
{
    this->accumOutGm = accumOutGm;
    this->vec2ResGm = vec2ResGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::AllocEventID()
{
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    if (packedInt8) {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            SetFlag<AscendC::HardEvent::V_MTE2>(PACKED_BANK_EVENT + bank);
            SetFlag<AscendC::HardEvent::MTE3_V>(PACKED_BANK_EVENT + bank);
        }
    } else {
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::FreeEventID()
{
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    if (packedInt8) {
        for (uint32_t bank = 0; bank < 2; ++bank) {
            WaitFlag<AscendC::HardEvent::V_MTE2>(PACKED_BANK_EVENT + bank);
            WaitFlag<AscendC::HardEvent::MTE3_V>(PACKED_BANK_EVENT + bank);
        }
    } else {
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    }
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::CopySinksIn()
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1U;
    dataCopyParams.blockLen = constInfo.qHeadNum * sizeof(T);
    dataCopyParams.srcStride = 0U;
    dataCopyParams.dstStride = 0U;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(sinksUb, sinksGm, dataCopyParams, padParams);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_SINKS_BUF_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_SINKS_BUF_FLAG);
    uint32_t repeatTimes = (constInfo.qHeadNum + BLOCK_ELEMENT_NUM - 1U) / BLOCK_ELEMENT_NUM; // 每次处理 8 datablocks
    Brcb(sinksBrcbUb, sinksUb, repeatTimes, {1, BLOCK_ELEMENT_NUM});
    PipeBarrier<PIPE_V>();

    DataCopyParams repeatParams;
    repeatParams.blockCount = 1; // 搬到有一个块超过单个vec核减分核M轴大小即可，核间切分每个vec256
    repeatParams.blockLen = constInfo.qHeadNum;
    repeatParams.srcStride = 0U;
    repeatParams.dstStride = 0U;
    for (uint32_t i = 1U; i <= 256U / constInfo.qHeadNum; i++) {
        DataCopy(sinksBrcbUb[constInfo.qHeadNum * BLOCK_ELEMENT_NUM * i], sinksBrcbUb, repeatParams);
    }
    PipeBarrier<PIPE_V>();
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::SliceAndContactSinksValue(uint32_t nIdx, uint32_t dealRowCount)
{
    // WholeReduceMax接口中repeatTimes支持范围（0,255），因此需要分多次调用WholeReduceMax，每次repeatTime=128
    uint32_t repeatTimesOnce = 128;
    uint32_t loopTimes = (dealRowCount + repeatTimesOnce - 1) / repeatTimesOnce;
    uint32_t repeatTimes = repeatTimesOnce;

    for (uint32_t loop = 0; loop < loopTimes; ++loop) {
        if (loop == loopTimes - 1) {
            repeatTimes = dealRowCount - loop * repeatTimesOnce;
        }
        WholeReduceMax(softmaxMaxDefaultUb[loop * repeatTimesOnce],
                       sinksBrcbUb[(nIdx + loop * repeatTimesOnce) * BLOCK_ELEMENT_NUM],
                       BLOCK_ELEMENT_NUM * BLOCK_ELEMENT_NUM, repeatTimes, 1, 0, 1, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::InitSoftmaxDefaultBuffer()
{
    CopySinksIn();
    Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
    Duplicate(softmaxSumDefaultUb, R0, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ElewiseCompute(const RunInfo &info, const LocalTensor<T> &mmResUb,
                                                              uint32_t dealRowCount, uint32_t columnCount)
{
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.softmaxScale), dealRowCount * columnCount);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessLse(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint64_t lseOffset;
    if (constInfo.outputLayout == SMLA_LAYOUT::TND) {
        uint32_t tBase = actualSeqLengthsQGm.GetValue(info.bIdx);
        lseOffset = (tBase + info.s1Idx) * constInfo.gSize +               // T轴、s1轴偏移
                    info.n2IdxReal * constInfo.qSeqSize * constInfo.gSize; // N2轴偏移
    } else if (constInfo.outputLayout == SMLA_LAYOUT::BSND) {
        lseOffset = info.bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.gSize + // B轴偏移
                    info.n2IdxReal * constInfo.qSeqSize * constInfo.gSize +                  // N2轴偏移
                    info.s1Idx * constInfo.gSize;                                            // S1轴偏移
    }
    lseOffset = lseOffset + mSplitInfo.nBufferStartM + mSplitInfo.vecStartM;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    auto sumTensor = softmaxSumUb[softmaxOffset];
    auto maxTensor = softmaxMaxUb[softmaxOffset];
    auto outLSETensor = outputBuff2.Get<T>();
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = mSplitInfo.vecDealM * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    PipeBarrier<PIPE_V>();
    Log(outLSETensor, sumTensor, mSplitInfo.vecDealM);
    PipeBarrier<PIPE_V>();
    Add(outLSETensor, outLSETensor, maxTensor, mSplitInfo.vecDealM);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);

    DataCopyPad(softmaxLseGm[lseOffset], outLSETensor, dataCopyParams);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                     LocalTensor<T> &mmResUb,
                                                                     LocalTensor<uint8_t> &softmaxTmpUb,
                                                                     uint32_t startRow, uint32_t dealRowCount,
                                                                     uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> inSumTensor;
    LocalTensor<T> inMaxTensor;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    if (info.isFirstSInnerLoop) {
        inMaxTensor = softmaxMaxDefaultUb[startRow];
        inSumTensor = softmaxSumDefaultUb;
    } else {
        uint32_t inIdx = (info.loop - 1) % (constInfo.preLoadNum);
        inMaxTensor = softmaxMaxUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
        inSumTensor = softmaxSumUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
    }
    if (actualColumnCount != 0) {
        SoftMaxShapeInfo srcShape{dealRowCount, columnCount, dealRowCount, actualColumnCount};
        SoftMaxTiling newTiling =
            SoftMaxFlashV2TilingFunc(srcShape, sizeof(T), sizeof(T), softmaxTmpUb.GetSize(), true, false);
        SoftmaxFlashV2<T, true, true, false, false, SMLA_SOFTMAX_FLASHV2_CFG_WITHOUT_BRC>(
            mmResUb, softmaxSumUb[softmaxOutOffset], softmaxMaxUb[softmaxOutOffset], mmResUb,
            softmaxExpUb[softmaxOutOffset], inSumTensor, inMaxTensor, softmaxTmpUb, newTiling, srcShape);
    } else {
        uint32_t dealRowCountAlign = SMLAAlign(dealRowCount, FP32_BLOCK_ELEMENT_NUM);
        DataCopy(softmaxSumUb[softmaxOutOffset], inSumTensor, dealRowCountAlign);
        PipeBarrier<PIPE_V>();
        DataCopy(softmaxMaxUb[softmaxOutOffset], inMaxTensor, dealRowCountAlign);
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                    uint32_t startRow, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t loopId)
{
    uint32_t computeSize = dealRowCount * columnCount;
    uint64_t inOutGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.mmResUbSize +
                             (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow) * columnCount;
    LocalTensor<MM1_OUT_T> mmResUb = inputBuff1.Get<MM1_OUT_T>();
    mmResUb = mmResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM1_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    DataCopy(mmResUb, mm1ResGm[inOutGmOffset], computeSize);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    ElewiseCompute(info, mmResUb, dealRowCount, columnCount);

    PipeBarrier<PIPE_V>();
    LocalTensor<T> tmpAFloorUb = tmpBuff1.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();

    SoftmaxFlashV2Compute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                          info.actualSingleProcessSInnerSize);

    PipeBarrier<PIPE_V>();
    LocalTensor<KV_T> tmpMMResCastTensor = outputBuff1.Get<KV_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);

    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, computeSize);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    pingpongFlag ^= 1; // pingpong 0 1 切换

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(vec1ResGm[inOutGmOffset], tmpMMResCastTensor, computeSize);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint32_t mSplitSize = info.actualSingleProcessSInnerSize == 0 ?
                              16 :
                              BASE_BLOCK_MAX_ELEMENT_NUM / info.actualSingleProcessSInnerSizeAlign;
    // 1. 向下8对齐是因为UB操作至少32B
    // 2. info.actualSingleProcessSInnerSizeAlign最大512, mSplitSize可以确保最小为16
    mSplitSize = mSplitSize / 8 * 8;

    if (mSplitSize > mSplitInfo.vecDealM) {
        mSplitSize = mSplitInfo.vecDealM;
    }
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mSplitInfo.vecDealM - (loopCount - 1) * mSplitSize;

    uint32_t sinkHeadIdx =
        (info.n2IdxReal * constInfo.gSize + mSplitInfo.nBufferStartM + mSplitInfo.vecStartM) % constInfo.qHeadNum;
    SliceAndContactSinksValue(sinkHeadIdx, mSplitInfo.vecDealM);

    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm1ResBaseBlock(info, mSplitInfo, i * mSplitSize, dealSize, info.actualSingleProcessSInnerSizeAlign, i);
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::GetRealS2Idx(int64_t s2GmOffset, int64_t &realS2Idx,
                                                            int64_t topkGmBaseOffset, const RunInfo &runInfo)
{
    int64_t cmpS2Offset = s2GmOffset;
    int64_t topkGmIdx = cmpS2Offset / constInfo.sparseBlockSize;
    if (unlikely(topkGmIdx >= constInfo.sparseBlockCount || s2GmOffset >= runInfo.v0S2DealSize)) {
        realS2Idx = -1;
        return;
    }
    realS2Idx = topkGm_.GetValue(topkGmBaseOffset + topkGmIdx) * static_cast<int64_t>(constInfo.sparseBlockSize) +
                static_cast<int64_t>(cmpS2Offset % constInfo.sparseBlockSize);
}

template <typename SMLAT>
__aicore__ inline bool SMLAVectorBlock<SMLAT>::PrepareVec0AddressCache(int64_t topkGmBaseOffset,
                                                                       const RunInfo &runInfo)
{
    if (v0CachedTopkBase_ == topkGmBaseOffset) {
        return v0PhysicalCacheValid_;
    }
    v0PhysicalCacheValid_ = false;
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    DataCopyExtParams copyParams;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    LocalTensor<int32_t> blockTableUb = inputBuff1.Get<int32_t>();
    copyParams.blockCount = 1;
    copyParams.blockLen = constInfo.cmpMaxBlockNumPerBatch * sizeof(int32_t);
    copyParams.srcStride = 0;
    const uint64_t tableBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo.cmpMaxBlockNumPerBatch;
    DataCopyPad(blockTableUb, cmpBlockTableGm_[tableBase], copyParams, padParams);
    LocalTensor<int32_t> sparseIdxUb = blockTableUb[V0_CACHE_MAX_BLOCK_NUM];
    copyParams.blockCount = V0_CACHE_MAX_TOPK_NUM / constInfo.s2BaseSize;
    copyParams.blockLen = constInfo.s2BaseSize / 2U * sizeof(int32_t);
    copyParams.srcStride = constInfo.s2BaseSize / 2U * sizeof(int32_t);
    DataCopyPad(sparseIdxUb,
                topkGm_[topkGmBaseOffset + GetSubBlockIdx() * (constInfo.s2BaseSize / 2U)], copyParams, padParams);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_V0BUF_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_V0BUF_FLAG);

    LocalTensor<int32_t> pageIdxUb = sparseIdxUb[V0_CACHE_TOPK_PER_AIV];
    LocalTensor<int32_t> offsetUb = pageIdxUb[V0_CACHE_TOPK_PER_AIV];
    LocalTensor<float> sparseFpUb = offsetUb[V0_CACHE_TOPK_PER_AIV].template ReinterpretCast<float>();
    LocalTensor<float> reduceWorkUb = sparseFpUb[V0_CACHE_TOPK_PER_AIV];
    LocalTensor<float> boundsUb = reduceWorkUb[V0_CACHE_TOPK_PER_AIV];
    Cast(sparseFpUb, sparseIdxUb, RoundMode::CAST_NONE, V0_CACHE_TOPK_PER_AIV);
    PipeBarrier<PIPE_V>();
    ReduceMin(boundsUb, sparseFpUb, reduceWorkUb, V0_CACHE_TOPK_PER_AIV, false);
    PipeBarrier<PIPE_V>();
    ReduceMax(boundsUb[8], sparseFpUb, reduceWorkUb, V0_CACHE_TOPK_PER_AIV, false);
    SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
    WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
    int64_t indexLimit = Min(static_cast<int64_t>(runInfo.cmpS2IdLimit),
                             static_cast<int64_t>(constInfo.cmpMaxBlockNumPerBatch) * constInfo.paCmpBlockSize);
    if (boundsUb.GetValue(0) < 0 || boundsUb.GetValue(8) >= indexLimit) {
        SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
        v0CachedTopkBase_ = topkGmBaseOffset;
        return false;
    }
    ShiftRight(pageIdxUb, sparseIdxUb, shiftRightNum_, V0_CACHE_TOPK_PER_AIV);
    PipeBarrier<PIPE_V>();
    ShiftLeft(offsetUb, pageIdxUb, shiftRightNum_, V0_CACHE_TOPK_PER_AIV);
    PipeBarrier<PIPE_V>();
    Sub(offsetUb, sparseIdxUb, offsetUb, V0_CACHE_TOPK_PER_AIV);
    ShiftLeft(pageIdxUb, pageIdxUb, static_cast<int32_t>(2), V0_CACHE_TOPK_PER_AIV);
    PipeBarrier<PIPE_V>();
    Gather(v0PhysicalCacheUb_, blockTableUb, pageIdxUb.template ReinterpretCast<uint32_t>(), 0,
           V0_CACHE_TOPK_PER_AIV);
    PipeBarrier<PIPE_V>();
    Muls(v0PhysicalCacheUb_, v0PhysicalCacheUb_, static_cast<int32_t>(constInfo.cmpKvStride0),
         V0_CACHE_TOPK_PER_AIV);
    Muls(offsetUb, offsetUb, static_cast<int32_t>(constInfo.kvHeadNum * constInfo.headDim),
         V0_CACHE_TOPK_PER_AIV);
    PipeBarrier<PIPE_V>();
    Add(v0PhysicalCacheUb_, v0PhysicalCacheUb_, offsetUb, V0_CACHE_TOPK_PER_AIV);
    SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
    WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_V0BUF_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    v0CachedTopkBase_ = topkGmBaseOffset;
    v0PhysicalCacheValid_ = true;
    return v0PhysicalCacheValid_;
}

template <typename SMLAT>
__aicore__ inline int64_t SMLAVectorBlock<SMLAT>::GetKeyGmOffset(int64_t realS2Idx, const RunInfo &runInfo,
                                                                 int64_t s2IdLimit)
{
    if (realS2Idx < 0 || realS2Idx >= s2IdLimit) {
        return -1;
    }
    int64_t realKeyGmOffset = 0;
    if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::PA_BBND) {
        int64_t blkTableIdx = realS2Idx / constInfo.paCmpBlockSize;
        int64_t blkTableOffset = realS2Idx % constInfo.paCmpBlockSize;
        if (packedInt8 && blkTableIdx >= constInfo.cmpMaxBlockNumPerBatch) {
            return -1;
        }
        const uint64_t tableBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo.cmpMaxBlockNumPerBatch;
        const int64_t blockId = cmpBlockTableGm_.GetValue(tableBase + blkTableIdx);
        if (packedInt8 && (blockId < 0 || blockId >= tilingData->cmpParams.cmpPageCount)) {
            return -1;
        }
        realKeyGmOffset = blockId * static_cast<int64_t>(constInfo.cmpKvStride0) +
                          blkTableOffset * static_cast<int64_t>(constInfo.kvHeadNum) *
                              (packedInt8 ? PACKED_BYTES : constInfo.headDim);

    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::BSND) {
        int64_t batchStride = (constInfo.cmpKvStride0 == 0) ? static_cast<int64_t>(constInfo.cmpSeqSize) *
                                                                  static_cast<int64_t>(constInfo.kvHeadNum) *
                                                                  static_cast<int64_t>(constInfo.headDim) :
                                                              static_cast<int64_t>(constInfo.cmpKvStride0);
        realKeyGmOffset =
            static_cast<int64_t>(runInfo.bIdx) * batchStride +
            realS2Idx * static_cast<int64_t>(constInfo.kvHeadNum) * static_cast<int64_t>(constInfo.headDim) +
            static_cast<int64_t>(runInfo.n2Idx) * static_cast<int64_t>(constInfo.headDim);
    } else if constexpr (KV_LAYOUT_T == SMLA_LAYOUT::TND) {
        realKeyGmOffset =
            runInfo.tensorCmpBOffset +
            realS2Idx * static_cast<int64_t>(constInfo.kvHeadNum) * static_cast<int64_t>(constInfo.headDim) +
            static_cast<int64_t>(runInfo.n2Idx) * static_cast<int64_t>(constInfo.headDim);
    }
    return realKeyGmOffset;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                              int64_t realS2Idx, int64_t keyBNBOffset,
                                                              int64_t s2IdLimit, const RunInfo &runInfo)
{
    if (keyBNBOffset < 0) {
        return;
    }
    int64_t validS2Count =
        (realS2Idx + constInfo.sparseBlockSize > s2IdLimit ? s2IdLimit - realS2Idx : constInfo.sparseBlockSize);
    DataCopyExtParams intriParams;
    intriParams.blockLen = validS2Count * constInfo.headDim * sizeof(KV_T);
    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    DataCopyPadExtParams<KV_T> padParams{false, 0, 0, 0};
    DataCopyPad(
        kvMergUb_[mergeMte3Idx % 2 * INPUT2_BUFFER_OFFSET / sizeof(KV_T) + (mte2Size - mte3Size) * constInfo.headDim],
        cmpKvGm_[keyBNBOffset], intriParams, padParams);
    mte2Size += validS2Count;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                        int64_t realS2Idx1, int64_t realS2Idx2, const RunInfo &runInfo)
{
    int64_t s2IdLimit = runInfo.cmpS2IdLimit;

    int64_t keyOffset1 = GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
    int64_t keyOffset2 = GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
    if (unlikely(keyOffset1 < 0 && keyOffset2 < 0)) {
        return;
    }

    int64_t keySrcStride = 0;
    keySrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) : (keyOffset2 - keyOffset1)) -
                    constInfo.sparseBlockSize * constInfo.headDim) *
                   sizeof(KV_T);
    if (unlikely(keySrcStride >= INT32_MAX || keySrcStride < 0 || realS2Idx1 + constInfo.sparseBlockSize >= s2IdLimit ||
                 realS2Idx2 + constInfo.sparseBlockSize >= s2IdLimit)) {
        // stride溢出、stride为负数、s2超长等异常场景，还原成2条搬运指令
        // 因为需要拷贝两块
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx1, keyOffset1, s2IdLimit, runInfo);
        CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, realS2Idx2, keyOffset2, s2IdLimit, runInfo);
    } else {
        DataCopyExtParams intriParams;
        intriParams.blockLen = constInfo.sparseBlockSize * constInfo.headDim * sizeof(KV_T);
        intriParams.blockCount = (keyOffset1 >= 0) + (keyOffset2 >= 0);
        intriParams.dstStride = 0;
        intriParams.srcStride = keySrcStride;
        DataCopyPadExtParams<KV_T> padParams{false, 0, 0, 0};

        int64_t startGmOffset = keyOffset1 > -1 ? keyOffset1 : keyOffset2;
        if (keyOffset2 > -1 && keyOffset2 < keyOffset1) {
            startGmOffset = keyOffset2;
        }
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * INPUT2_BUFFER_OFFSET / sizeof(KV_T) +
                              (mte2Size - mte3Size) * constInfo.headDim],
                    cmpKvGm_[startGmOffset], intriParams, padParams);
        mte2Size += ((keyOffset1 > -1) + (keyOffset2 > -1)) * constInfo.sparseBlockSize;
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::CopyInKvFromPhysicalCache(int64_t &mte2Size, int64_t mte3Size,
                                                                         int64_t mergeMte3Idx, int64_t cacheIdx0,
                                                                         int64_t cacheIdx1)
{
    int64_t keyOffset0 = static_cast<int64_t>(v0PhysicalCacheUb_.GetValue(cacheIdx0));
    int64_t keyOffset1 = static_cast<int64_t>(v0PhysicalCacheUb_.GetValue(cacheIdx1));
    int64_t keySrcStride = ((keyOffset0 > keyOffset1 ? keyOffset0 - keyOffset1 : keyOffset1 - keyOffset0) -
                            static_cast<int64_t>(constInfo.headDim)) *
                           sizeof(KV_T);
    if (unlikely(keySrcStride >= INT32_MAX || keySrcStride < 0)) {
        DataCopyExtParams singleParams;
        singleParams.blockCount = 1;
        singleParams.blockLen = constInfo.headDim * sizeof(KV_T);
        singleParams.srcStride = 0;
        singleParams.dstStride = 0;
        DataCopyPadExtParams<KV_T> padParams{false, 0, 0, 0};
        int64_t ubOffset = mergeMte3Idx % 2 * INPUT2_BUFFER_OFFSET / sizeof(KV_T) +
                           (mte2Size - mte3Size) * constInfo.headDim;
        DataCopyPad(kvMergUb_[ubOffset], cmpKvGm_[keyOffset0], singleParams, padParams);
        DataCopyPad(kvMergUb_[ubOffset + constInfo.headDim], cmpKvGm_[keyOffset1], singleParams, padParams);
    } else {
        DataCopyExtParams pairParams;
        pairParams.blockCount = 2;
        pairParams.blockLen = constInfo.headDim * sizeof(KV_T);
        pairParams.srcStride = keySrcStride;
        pairParams.dstStride = 0;
        DataCopyPadExtParams<KV_T> padParams{false, 0, 0, 0};
        int64_t startGmOffset = keyOffset0 < keyOffset1 ? keyOffset0 : keyOffset1;
        DataCopyPad(kvMergUb_[mergeMte3Idx % 2 * INPUT2_BUFFER_OFFSET / sizeof(KV_T) +
                              (mte2Size - mte3Size) * constInfo.headDim],
                    cmpKvGm_[startGmOffset], pairParams, padParams);
    }
    mte2Size += 2;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::UnpackInt8Rows(int64_t bank, int64_t count)
{
    auto bytes = inputBuff2.Get<int8_t>()[bank * INPUT2_BUFFER_OFFSET];
    auto output = kvMergUb_[bank * INPUT2_BUFFER_OFFSET / sizeof(KV_T)];
    // The output bank holds halves until the widening Cast consumes them. Vec1/Vec2 use
    // tmpBuff1 at other stages; no intermediate from this batch survives the final Cast.
    auto halves = output.template ReinterpretCast<half>();
    auto floats = tmpBuff1.Get<float>();
    auto scales = floats[FLOAT_BATCH_SIZE];
    for (int64_t row = 0; row < count; ++row) {
        auto raw = bytes[RAW_OFFSET + row * PACKED_BYTES];
        Cast(halves[row * KV_DIM], raw, AscendC::RoundMode::CAST_NONE, KV_DIM);
        Brcb(scales[row * GROUP_COUNT * BLOCK_ELEMENT_NUM], raw[KV_DIM].template ReinterpretCast<float>(), 1,
             {1, GROUP_COUNT});
    }
    PipeBarrier<PIPE_V>();
    // No following vector operation reads the packed area. MTE2 can refill it
    // while the output area in the same bank is still held by V or MTE3.
    SetFlag<AscendC::HardEvent::V_MTE2>(PACKED_BANK_EVENT + bank);
    Cast(floats, halves, AscendC::RoundMode::CAST_NONE, count * KV_DIM);
    PipeBarrier<PIPE_V>();
    Mul(floats, floats, scales, GROUP_WIDTH, count * GROUP_COUNT, {1, 1, 0, 8, 8, 1});
    PipeBarrier<PIPE_V>();
    Cast(output, floats, AscendC::RoundMode::CAST_RINT, count * KV_DIM);
    PipeBarrier<PIPE_V>();
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size,
                                                                 int64_t s2GmStartOffset, int64_t mergeMte3Idx,
                                                                 const RunInfo &runInfo)
{
    if (mte2Size <= mte3Size) {
        return;
    }
    const int64_t bank = mergeMte3Idx % 2;
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(bank + SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(bank + SYNC_INPUT_BUF2_FLAG);
    WriteGatheredRows(bank, s2GmStartOffset + mte3Size, mte2Size - mte3Size, runInfo);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::WriteGatheredRows(int64_t bank, int64_t dstRow, int64_t rows,
                                                                 const RunInfo &info)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = rows;
    dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    DataCopyPad(kvMergeGm_[info.cmpLoop % MERGE_CACHE_GM_BUF_NUM * 512 * 512 + dstRow * constInfo.headDim],
                kvMergUb_[bank * INPUT2_BUFFER_OFFSET / sizeof(KV_T)], dataCopyParams);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::CopyPackedPair(PackedBatch &batch, int64_t first, int64_t second)
{
    if (first < 0 && second < 0) {
        return;
    }
    if (batch.rows == 0) {
        WaitFlag<AscendC::HardEvent::V_MTE2>(PACKED_BANK_EVENT + batch.bank);
    }
    auto raw = inputBuff2.Get<int8_t>()[batch.bank * INPUT2_BUFFER_OFFSET + RAW_OFFSET];
    const int64_t gap = second - first - static_cast<int64_t>(PACKED_BYTES);
    if (first >= 0 && gap >= 0 && gap <= INT32_MAX) {
        DataCopyExtParams pair{2, PACKED_BYTES, static_cast<uint32_t>(gap), 0, 0};
        DataCopyPadExtParams<int8_t> noPadding{false, 0, 0, 0};
        DataCopyPad(raw[batch.rows * PACKED_BYTES], packedCmpGm_[first], pair, noPadding);
        batch.rows += 2;
        return;
    }
    if (first >= 0) {
        DataCopy(raw[batch.rows * PACKED_BYTES], packedCmpGm_[first], PACKED_BYTES);
        ++batch.rows;
    }
    if (second >= 0) {
        DataCopy(raw[batch.rows * PACKED_BYTES], packedCmpGm_[second], PACKED_BYTES);
        ++batch.rows;
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::FinishPackedBatch(const PackedBatch &batch, const RunInfo &info)
{
    const uint64_t event = PACKED_BANK_EVENT + batch.bank;
    WaitFlag<AscendC::HardEvent::MTE2_V>(event);
    WaitFlag<AscendC::HardEvent::MTE3_V>(event);
    UnpackInt8Rows(batch.bank, batch.rows);
    SetFlag<AscendC::HardEvent::V_MTE3>(event);
    WaitFlag<AscendC::HardEvent::V_MTE3>(event);
    WriteGatheredRows(batch.bank, batch.dstRow, batch.rows, info);
    if (info.streamPackedQk && batch.dstRow < PACKED_QK_PREFIX_ROWS &&
        batch.dstRow + batch.rows >= PACKED_QK_PREFIX_ROWS) {
        AscendC::CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(PACKED_QK_PREFIX_READY);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(event);
}

template <typename SMLAT>
__aicore__ inline bool SMLAVectorBlock<SMLAT>::PackedIdsInRange(const LocalTensor<int32_t> &ids,
                                                                const LocalTensor<float> &work, int64_t limit)
{
    // The table capacity and the 32-byte offset limit keep both ID ranges exact in FP32.
    constexpr uint32_t lanes = 64;
    constexpr uint32_t repeats = PACKED_ROWS_PER_AIV / lanes;
    constexpr auto order = ReduceOrder::ORDER_ONLY_VALUE;
    auto partial = work[PACKED_ROWS_PER_AIV];
    auto bounds = partial[16];
    Cast(work, ids, RoundMode::CAST_NONE, PACKED_ROWS_PER_AIV);
    PipeBarrier<PIPE_V>();
    WholeReduceMin(partial, work, lanes, repeats, 1, 1, 8, order);
    WholeReduceMax(partial[8], work, lanes, repeats, 1, 1, 8, order);
    PipeBarrier<PIPE_V>();
    WholeReduceMin(bounds, partial, repeats, 1, 1, 1, 8, order);
    WholeReduceMax(bounds[8], partial[8], repeats, 1, 1, 1, 8, order);
    SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_BUF1_FLAG);
    return bounds.GetValue(0) >= 0.0f && bounds.GetValue(8) < static_cast<float>(limit);
}

template <typename SMLAT>
__aicore__ inline bool SMLAVectorBlock<SMLAT>::PreparePackedAddresses(const RunInfo &info,
                                                                      int64_t firstIndex)
{
    // Borrow the first Vec1/Vec2 input bank only during address preparation.
    constexpr uint32_t count = PACKED_ROWS_PER_AIV;
    static_assert((PACKED_TABLE_CAPACITY + 4 * count + 32) * sizeof(int32_t) <= INPUT1_BUFFER_OFFSET);
    static_assert(count * sizeof(int32_t) <= V0_VEC2_TEMP_OFFSET);
    auto table = inputBuff1.Get<int32_t>();
    auto indices = table[PACKED_TABLE_CAPACITY];
    auto page = indices[count];
    auto row = page[count];
    auto offsets = v0ValidSizeUb_;
    const uint32_t pages = constInfo.cmpMaxBlockNumPerBatch;
    const int32_t shift = constInfo.paCmpBlockSize == 64 ? 6 : 7;

    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    DataCopyExtParams params{1, pages * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(table, cmpBlockTableGm_[static_cast<uint64_t>(info.bIdx) * pages], params, pad);
    DataCopy(indices, topkGm_[firstIndex], count);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    // Check logical rows before gathering from the request's local page table.
    auto work = row[count].template ReinterpretCast<float>();
    const int64_t capacity = static_cast<int64_t>(pages) * constInfo.paCmpBlockSize;
    if (!PackedIdsInRange(indices, work, Min(info.cmpS2IdLimit, capacity))) {
        SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
        return false;
    }
    ShiftRight(page, indices, shift, count);
    PipeBarrier<PIPE_V>();
    ShiftLeft(row, page, shift, count);
    PipeBarrier<PIPE_V>();
    Sub(row, indices, row, count);
    ShiftLeft(page, page, static_cast<int32_t>(2), count);
    PipeBarrier<PIPE_V>();
    Gather(offsets, table, page.template ReinterpretCast<uint32_t>(), 0, count);
    PipeBarrier<PIPE_V>();
    // Gathered IDs address the entire physical pool, not this request's page table.
    if (!PackedIdsInRange(offsets, work, tilingData->cmpParams.cmpPageCount)) {
        SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
        return false;
    }
    // A row is 17 aligned blocks. Use the physical pitch, including padding, in the same units.
    Muls(offsets, offsets, static_cast<int32_t>(constInfo.cmpKvStride0 / BYTE_BLOCK), count);
    Muls(row, row, static_cast<int32_t>(PACKED_BYTES / BYTE_BLOCK), count);
    PipeBarrier<PIPE_V>();
    Add(offsets, offsets, row, count);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_S>(SYNC_INPUT_BUF1_FLAG);
    return true;
}

template <typename SMLAT>
template <bool VECTOR_ADDRESS>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessPackedGather(const RunInfo &info, int64_t topkBase, int64_t begin,
                                                                   int64_t end)
{
    PackedBatch pending{};
    int64_t dstRow = begin;
    for (int64_t pos = begin; pos < end;) {
        PackedBatch batch{mergeMte3Idx % 2, 0, dstRow};
        while (pos < end && batch.rows + 2 <= PACKED_BATCH_ROWS) {
            if constexpr (VECTOR_ADDRESS) {
                const uint32_t i = static_cast<uint32_t>(pos - begin);
                const int64_t first = v0ValidSizeUb_.GetValue(i);
                const int64_t second = v0ValidSizeUb_.GetValue(i + 1);
                CopyPackedPair(batch, first * BYTE_BLOCK, second * BYTE_BLOCK);
            } else {
                int64_t first, second;
                GetRealS2Idx(pos, first, topkBase, info);
                if (first < 0) {
                    pos = end;
                    break;
                }
                GetRealS2Idx(pos + 1, second, topkBase, info);
                CopyPackedPair(batch, GetKeyGmOffset(first, info, info.cmpS2IdLimit),
                               GetKeyGmOffset(second, info, info.cmpS2IdLimit));
            }
            pos += 2;
        }
        if (batch.rows == 0) {
            break;
        }
        SetFlag<AscendC::HardEvent::MTE2_V>(PACKED_BANK_EVENT + batch.bank);
        // Enqueue this gather before submitting the preceding batch to vector.
        if (pending.rows != 0) {
            FinishPackedBatch(pending, info);
        }
        pending = batch;
        dstRow += batch.rows;
        ++mergeMte3Idx;
    }
    if (pending.rows != 0) {
        FinishPackedBatch(pending, info);
    }
    if (info.streamPackedQk && dstRow < PACKED_QK_PREFIX_ROWS) {
        // A padded TopK may terminate before filling the panel.
        AscendC::CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(PACKED_QK_PREFIX_READY);
    }
}

// b s1 k
template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec0L(const RunInfo &runInfo)
{
    int64_t s2ProcessSize = runInfo.v0S2DealSize;
    int64_t s2Pair = CeilDiv(s2ProcessSize, 2 * constInfo.sparseBlockSize);
    int64_t s2SplitPoint = SMLAAlign(s2Pair, 2) * constInfo.sparseBlockSize;
    int64_t s2GmStartOffset = GetSubBlockIdx() == 0 ? 0 : s2SplitPoint;
    int64_t s2GmLimit = GetSubBlockIdx() == 0 ? s2SplitPoint : s2ProcessSize;
    if (s2GmLimit > s2ProcessSize) {
        s2GmLimit = s2ProcessSize;
    }
    if (packedInt8) {
        const int64_t topkGmBaseOffset = runInfo.topKBaseOffset + runInfo.v0S2Start;
        // The second vector subblock owns rows [256,512) and has no writes to the first panel.
        if (runInfo.streamPackedQk && s2GmStartOffset != 0) {
            AscendC::CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(PACKED_QK_PREFIX_READY);
        }
        // G64 indices are a valid causal prefix followed by -1 padding. The last entry
        // distinguishes a full TopK from a padded replay without changing the graph.
        const auto rows = constInfo.paCmpBlockSize;
        constexpr uint32_t fullTopK = 2 * PACKED_ROWS_PER_AIV;
        if (tilingData->cmpParams.g64OffsetsFitInt32 && s2ProcessSize == fullTopK &&
            constInfo.sparseBlockCount == fullTopK && (rows == 64 || rows == 128) &&
            constInfo.cmpMaxBlockNumPerBatch <= PACKED_TABLE_CAPACITY &&
            topkGm_.GetValue(topkGmBaseOffset + fullTopK - 1) >= 0 &&
            PreparePackedAddresses(runInfo, topkGmBaseOffset + s2GmStartOffset)) {
            ProcessPackedGather<true>(runInfo, topkGmBaseOffset, s2GmStartOffset, s2GmLimit);
        } else {
            ProcessPackedGather<false>(runInfo, topkGmBaseOffset, s2GmStartOffset, s2GmLimit);
        }
        return;
    }
    if (s2GmStartOffset >= s2GmLimit) {
        return;
    }
    if constexpr (IS_VEC_S2PHYADDR) {
        // Only enabled kernels prepare and validate the cache at runtime.
        if (runInfo.v0S2Start == 0 && runInfo.v0S2DealSize == V0_CACHE_MAX_TOPK_NUM &&
            PrepareVec0AddressCache(runInfo.topKBaseOffset, runInfo)) {
            ProcessVec0LImpl<true>(runInfo, s2GmStartOffset, s2GmLimit);
        } else {
            ProcessVec0LImpl<false>(runInfo, s2GmStartOffset, s2GmLimit);
        }
    } else {
        ProcessVec0LImpl<false>(runInfo, s2GmStartOffset, s2GmLimit);
    }
}

template <typename SMLAT>
template <bool USE_PHYSICAL_CACHE>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec0LImpl(
    const RunInfo &runInfo, int64_t s2GmStartOffset, int64_t s2GmLimit)
{
    int64_t topkGmBaseOffset = runInfo.topKBaseOffset + runInfo.v0S2Start;
    int64_t mte2Size = 0;
    int64_t mte3Size = 0;
    int64_t s2IdxArray0 = -1;
    int64_t s2IdxArray1 = -1;
    bool needWaitMte3ToMte2 = true;
    // 处理两个基本块
    for (int64_t s2GmOffsetArray = s2GmStartOffset; s2GmOffsetArray < s2GmLimit;
         s2GmOffsetArray += 2 * constInfo.sparseBlockSize) {
        if (needWaitMte3ToMte2) {
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);
            needWaitMte3ToMte2 = false;
        }
        if constexpr (USE_PHYSICAL_CACHE) {
            int64_t cacheIdx0 = runInfo.v0S2Start / constInfo.s2BaseSize * (constInfo.s2BaseSize / 2U) +
                                s2GmOffsetArray - s2GmStartOffset;
            CopyInKvFromPhysicalCache(mte2Size, mte3Size, mergeMte3Idx, cacheIdx0, cacheIdx0 + 1);
        } else {
            GetRealS2Idx(s2GmOffsetArray, s2IdxArray0, topkGmBaseOffset, runInfo);
            if (unlikely(s2IdxArray0 < 0)) {
                CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);
                mergeMte3Idx++;
                break;
            }
            GetRealS2Idx(s2GmOffsetArray + constInfo.sparseBlockSize, s2IdxArray1, topkGmBaseOffset, runInfo);
            CopyInKv(mte2Size, mte3Size, mergeMte3Idx, s2IdxArray0, s2IdxArray1, runInfo);
        }
        if ((mte2Size - mte3Size + 2 * constInfo.sparseBlockSize > INPUT2_BUFFER_OFFSET / (KV_DIM * sizeof(KV_T))) ||
            s2GmOffsetArray + 2 * constInfo.sparseBlockSize >= s2GmLimit) {
            CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
            mte3Size = mte2Size;
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % 2 + SYNC_INPUT_BUF2_FLAG);
            mergeMte3Idx++;
            needWaitMte3ToMte2 = true;
        }
    }
    return;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec1L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }

        if constexpr (HEAD_RATIO_ONE) {
            CrossCoreWaitFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
        } else {
            CrossCoreWaitFlag(constInfo.syncC1V1);
        }
        // vec1 compute
        ProcessVec1SingleBuf(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C2);

        // move lse for flash decode or FA
        if (constInfo.returnSoftmaxLse && info.s2Idx == info.curSInnerLoopTimes - 1) {
            ProcessLse(info, mSplitInfo);
        }
    }
}

template <typename SMLAT>
__aicore__ inline uint64_t SMLAVectorBlock<SMLAT>::CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx)
{
    return 0;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }

    ProcessVec2Inner(info, mSplitInfo, 0, mSplitInfo.vecDealM);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec2L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }
        if constexpr (HEAD_RATIO_ONE) {
            CrossCoreWaitFlag<ConstInfo::SMLA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V2);
        } else {
            CrossCoreWaitFlag(constInfo.syncC2V2);
        }
        ProcessVec2SingleBuf(info, mSplitInfo);
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                uint32_t mStartRow, uint32_t mDealSize)
{
    uint32_t mSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / constInfo.headDim;
    if (mSplitSize > mDealSize) {
        mSplitSize = mDealSize;
    }

    uint32_t loopCount = (mDealSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mDealSize - (loopCount - 1) * mSplitSize;
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm2ResBaseBlock(info, mSplitInfo, i * mSplitSize + mStartRow, dealSize, constInfo.headDim,
                             constInfo.headDim);
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                                 uint32_t wsMStart, uint32_t dealRowCount,
                                                                 uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> tmp = outputBuff1.Get<T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(tmp, bmm2ResUb, columnCount * dealRowCount);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    uint64_t accumTmpOutNum = CalcAccumOffset(info.bIdx, info.gS1Idx);
    uint64_t offset =
        accumTmpOutNum * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim +              // taskoffset
        info.tndCoreStartKVSplitPos * constInfo.kvHeadNum * constInfo.mBaseSize * constInfo.headDim + // 份数offset
        wsMStart * actualColumnCount;                                                                 // m轴offset
    GlobalTensor<T> dst = accumOutGm[offset];
    if (info.actualSingleProcessSInnerSize == 0) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = dealRowCount;
        dataCopyParams.blockLen = actualColumnCount * sizeof(T);
        dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(dst, tmp, dataCopyParams);
    } else {
        matmul::InitOutput<T>(dst, dealRowCount * actualColumnCount, ConstInfo::FLOAT_ZERO);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb,
                                                                    uint32_t wsMStart, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[info.attenOutOffset + wsMStart * actualColumnCount], attenOutUb, dataCopyParams);
    return;
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                                  uint32_t wsMStart, uint32_t dealRowCount,
                                                                  uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputBuff1.Get<OUT_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, dealRowCount * columnCount);
    } else {
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, dealRowCount * columnCount);
    }

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    Bmm2DataCopyOutTrans(info, tmpBmm2ResCastTensor, wsMStart, dealRowCount, columnCount, actualColumnCount);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                              uint32_t wsMStart, uint32_t dealRowCount,
                                                              uint32_t columnCount, uint32_t actualColumnCount)
{
    if constexpr (FLASH_DECODE) {
        if (info.tndIsS2SplitCore) {
            Bmm2FDDataCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        } else {
            Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        }
    } else {
        Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                                    uint32_t startRow, uint32_t dealRowCount,
                                                                    uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t mStart = mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow;
    uint64_t srcGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + mStart * columnCount;
    LocalTensor<MM2_OUT_T> tmpBmm2ResUb = inputBuff1.Get<MM2_OUT_T>();
    tmpBmm2ResUb = tmpBmm2ResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    DataCopy(tmpBmm2ResUb, mm2ResGm[srcGmOffset], vec2ComputeSize);

    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    bmm2ResUb.SetSize(vec2ComputeSize);
    DataCopy(bmm2ResUb, tmpBmm2ResUb, vec2ComputeSize);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    pingpongFlag ^= 1; // pingpong 0 1切换

    uint32_t inOutBaseOffset = mStart * columnCount;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;

    if constexpr (!HEAD_RATIO_ONE) {
        if (!info.isFirstSInnerLoop) {
            event_t eventIdMte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);

            LocalTensor<MM2_OUT_T> bmm2ResPreUb = inputBuff1.Get<MM2_OUT_T>();
            bmm2ResPreUb = bmm2ResPreUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T)];
            WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

            uint64_t vec2ResGmOffset =
                ((info.loop - 1) % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + inOutBaseOffset;
            DataCopy(bmm2ResPreUb, vec2ResGm[vec2ResGmOffset], vec2ComputeSize);

            SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
            WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

            uint32_t idx = info.loop % (constInfo.preLoadNum);
            LocalTensor<T> expUb = v0ValidSizeBuff.Get<T>()[384];
            Brcb(expUb, softmaxExpUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset], (dealRowCount + 7) / 8,
                 {1, 8});
            PipeBarrier<PIPE_V>();

            RowMuls(bmm2ResPreUb, bmm2ResPreUb, expUb, dealRowCount, columnCount, actualColumnCount);
            AscendC::PipeBarrier<PIPE_V>();
            Add(bmm2ResUb, bmm2ResUb, bmm2ResPreUb, vec2ComputeSize);
            AscendC::PipeBarrier<PIPE_V>();

            SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
            pingpongFlag ^= 1;
        }

        if (info.isLastS2Loop) {
            uint32_t idx = info.loop % (constInfo.preLoadNum);
            LocalTensor<T> tmpSumUb = v0ValidSizeBuff.Get<T>()[384];
            Brcb(tmpSumUb, softmaxSumUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset],
                 (dealRowCount + 7) / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            RowDivs(bmm2ResUb, bmm2ResUb, tmpSumUb, dealRowCount, columnCount, actualColumnCount);
            PipeBarrier<PIPE_V>();
            Bmm2ResCopyOut(info, bmm2ResUb, mStart, dealRowCount, columnCount, actualColumnCount);
        } else {
            LocalTensor<T> outUb = outputBuff1.Get<T>();
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
            DataCopy(outUb, bmm2ResUb, dealRowCount * columnCount);
            SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
            WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
            uint64_t vec2ResGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + inOutBaseOffset;
            DataCopy(vec2ResGm[vec2ResGmOffset], outUb, vec2ComputeSize);
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
        }
    } else {
        // 除第一个循环外，均需要更新中间计算结果
        if (!info.isFirstSInnerLoop) {
            event_t eventIdMte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);

            LocalTensor<MM2_OUT_T> bmm2ResPreUb = inputBuff1.Get<MM2_OUT_T>();
            bmm2ResPreUb = bmm2ResPreUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T)];
            WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

            uint64_t accumGmOffset =
                ((info.loop - 1) % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + inOutBaseOffset;
            DataCopy(bmm2ResPreUb, mm2ResGm[accumGmOffset], vec2ComputeSize);

            SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
            WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

            uint32_t idx = info.loop % (constInfo.preLoadNum);
            LocalTensor<T> expUb = v0ValidSizeBuff.Get<T>()[384]; // sumUb用临时内存 16 * 32B  = 512B
            Brcb(expUb, softmaxExpUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset], (dealRowCount + 7) / 8,
                 {1, 8});
            PipeBarrier<PIPE_V>();

            RowMuls(bmm2ResPreUb, bmm2ResPreUb, expUb, dealRowCount, columnCount, actualColumnCount);
            AscendC::PipeBarrier<PIPE_V>();
            Add(bmm2ResUb, bmm2ResUb, bmm2ResPreUb, vec2ComputeSize);
            AscendC::PipeBarrier<PIPE_V>();

            SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
            pingpongFlag ^= 1; // pingpong 0 1 切换
        }

        // 最后一次输出计算结果，否则将中间结果暂存至workspace
        if (info.isLastS2Loop) {
            uint32_t idx = info.loop % (constInfo.preLoadNum);
            LocalTensor<T> tmpSumUb = v0ValidSizeBuff.Get<T>()[384]; // sumUb用临时内存 16 * 32B  = 512B
            Brcb(tmpSumUb, softmaxSumUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset],
                 (dealRowCount + 7) / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            RowDivs(bmm2ResUb, bmm2ResUb, tmpSumUb, dealRowCount, columnCount, actualColumnCount);
            PipeBarrier<PIPE_V>();
            Bmm2ResCopyOut(info, bmm2ResUb, mStart, dealRowCount, columnCount, actualColumnCount);
        } else if (!info.isFirstSInnerLoop) {
            LocalTensor<T> outUb = outputBuff1.Get<T>();
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
            DataCopy(outUb, bmm2ResUb, dealRowCount * columnCount);
            SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
            WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
            uint64_t accumGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.bmm2ResUbSize + inOutBaseOffset;
            DataCopy(mm2ResGm[accumGmOffset], outUb, vec2ComputeSize);
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
        }
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub,
                                                       LocalTensor<float> src1Ub, uint32_t dealRowCount,
                                                       uint32_t columnCount, uint32_t actualColumnCount)
{
    // divs by row, 每行的元素除以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] / src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount], src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    uint32_t dtypeMask = FP32_REPEAT_ELEMENT_NUM;
    uint32_t dLoop = actualColumnCount / dtypeMask;
    uint32_t dRemain = actualColumnCount % dtypeMask;

    BinaryRepeatParams repeatParamsDiv;
    repeatParamsDiv.src0BlkStride = 1;
    repeatParamsDiv.src1BlkStride = 0;
    repeatParamsDiv.dstBlkStride = 1;
    repeatParamsDiv.src0RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsDiv.src1RepStride = 1;
    repeatParamsDiv.dstRepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    uint32_t columnRepeatCount = dLoop;
    if (columnRepeatCount <= dealRowCount) {
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dLoop; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub, dtypeMask, dealRowCount, repeatParamsDiv);
            offset += dtypeMask;
        }
    } else {
        BinaryRepeatParams columnRepeatParams;
        columnRepeatParams.src0BlkStride = 1;
        columnRepeatParams.src1BlkStride = 0;
        columnRepeatParams.dstBlkStride = 1;
        columnRepeatParams.src0RepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
        columnRepeatParams.src1RepStride = 0;
        columnRepeatParams.dstRepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dealRowCount; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub[i * FP32_BLOCK_ELEMENT_NUM], dtypeMask, columnRepeatCount,
                columnRepeatParams);
            offset += columnCount;
        }
    }
    if (dRemain > 0) {
        Div(dstUb[dLoop * dtypeMask], src0Ub[dLoop * dtypeMask], src1Ub, dRemain, dealRowCount, repeatParamsDiv);
    }
}

template <typename SMLAT>
__aicore__ inline void SMLAVectorBlock<SMLAT>::RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub,
                                                       LocalTensor<T> src1Ub, uint32_t dealRowCount,
                                                       uint32_t columnCount, uint32_t actualColumnCount)
{
    // muls by row, 每行的元素乘以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] * src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount] src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    // dealRowCount is repeat times, must be less 256
    uint32_t repeatElementNum = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockElementNum = FP32_BLOCK_ELEMENT_NUM;

    if constexpr (std::is_same<T, half>::value) {
        // 此限制由于每个repeat至多连续读取256B数据
        repeatElementNum = FP32_REPEAT_ELEMENT_NUM * 2; // 256/4 * 2=128
        blockElementNum = FP32_BLOCK_ELEMENT_NUM * 2;   // 32/4 * 2 = 16
    }

    // 每次只能连续读取256B的数据进行计算，故每次只能处理256B/sizeof(dType)=
    // 列方向分dLoop次，每次处理8列数据
    uint32_t dLoop = actualColumnCount / repeatElementNum;
    uint32_t dRemain = actualColumnCount % repeatElementNum;
    // REPEATE_STRIDE_UP_BOUND=256， 此限制由于src0RepStride数据类型为uint8之多256个datablock间距
    if (columnCount < REPEATE_STRIDE_UP_BOUND * blockElementNum) {
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = columnCount / blockElementNum;
        repeatParams.src1RepStride = 1;
        repeatParams.dstRepStride = columnCount / blockElementNum;

        // 如果以列为repeat所处理的次数小于行处理次数，则以列方式处理。反之则以行进行repeat处理
        if (dLoop <= dealRowCount) {
            uint32_t offset = 0;
            for (uint32_t i = 0; i < dLoop; i++) {
                Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRowCount, repeatParams);
                offset += repeatElementNum;
            }
        } else {
            BinaryRepeatParams columnRepeatParams;
            columnRepeatParams.src0BlkStride = 1;
            columnRepeatParams.src1BlkStride = 0;
            columnRepeatParams.dstBlkStride = 1;
            columnRepeatParams.src0RepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            columnRepeatParams.src1RepStride = 0;
            columnRepeatParams.dstRepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum,
                    dLoop, columnRepeatParams);
            }
        }

        // 最后一次完成[dealRowCount, dRemain] * [dealRowCount, blockElementNum] 只计算有效部分
        if (dRemain > 0) {
            Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRowCount,
                repeatParams);
        }
    } else {
        BinaryRepeatParams repeatParams;
        repeatParams.src0RepStride = 8; // 每个repeat为256B数据，正好8个datablock
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        // 每次计算一行，共计算dealRowCount行
        for (uint32_t i = 0; i < dealRowCount; i++) {
            // 计算一行中的dLoop个repeat, 每个repeat计算256/block_size 个data_block
            Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum, dLoop,
                repeatParams);
            //  计算一行中的尾块
            if (dRemain > 0) {
                Mul(dstUb[i * columnCount + dLoop * repeatElementNum],
                    src0Ub[i * columnCount + dLoop * repeatElementNum], src1Ub[i * blockElementNum], dRemain, 1,
                    repeatParams);
            }
        }
    }
}
} // namespace SMLAInt8KvKernel
#endif // SPARSE_FLASH_MLA_INT8_KV_CSA_BLOCK_VECTOR_H
