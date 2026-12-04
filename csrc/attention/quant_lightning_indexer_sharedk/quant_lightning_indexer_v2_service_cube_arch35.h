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
 * \file quant_lightning_indexer_v2_service_cube_arch35.h
 * \brief use 5 buffer for matmul l1, better pipeline
 */
#ifndef QUANT_LIGHTNING_INDEXER_V2_SERVICE_CUBE_H
#define QUANT_LIGHTNING_INDEXER_V2_SERVICE_CUBE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "quant_lightning_indexer_v2_common_arch35.h"

namespace QLIV2Kernel {
using namespace QLIV2Common;
template <typename QLIV2T>
class QLIV2Matmul {
public:
    using Q_T = typename QLIV2T::queryType;
    using K_T = typename QLIV2T::keyType;
    using QK_T = typename QLIV2T::queryKeyType;
    using SCALE_T = typename QLIV2T::scaleType;
    // MXFP4的GM/L1按uint8_t存packed字节，Load2DMX源操作数语义使用原始E2M1类型。
    using MX_DATA_SRC_T = std::conditional_t<QLIV2T::isMxFp4, typename QLIV2T::rawQueryType, Q_T>;
    // Load2DMX要求：fp8_e4m3fn_t源操作数的dst使用mx_fp8_e4m3_t；其他类型dst与src一致。
    using MX_DATA_DST_T = std::conditional_t<QLIV2T::isMxFp8, mx_fp8_e4m3_t, MX_DATA_SRC_T>;
    using L0_Q_T = std::conditional_t<QLIV2T::isMx, MX_DATA_DST_T, Q_T>;
    using L0_K_T = std::conditional_t<QLIV2T::isMx, MX_DATA_DST_T, K_T>;
    using CL0_T = std::conditional_t<std::is_same_v<QK_T, int32_t>, int32_t, float>;

    __aicore__ inline QLIV2Matmul(){};
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitMm1GlobalTensor(const GlobalTensor<int32_t> &blkTableGm, const GlobalTensor<K_T> &keyGm,
                                               const GlobalTensor<Q_T> &queryGm,
                                               const GlobalTensor<bfloat16_t> &keyScaleGmBf16 = {},
                                               const GlobalTensor<bfloat16_t> &queryScaleGmBf16 = {});
    __aicore__ inline void InitParams(const ConstInfo &constInfo);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void RunFastCubeLoop(uint32_t bIdx, uint32_t s2Start, uint32_t numSteps,
                                           uint64_t tensorQueryOffset, uint64_t tensorQScaleOffset);
    __aicore__ inline void RunFastCubeLoopT4N256(uint32_t bIdx, uint32_t s2Start, uint32_t numSteps,
                                                 uint64_t tensorQueryOffset, uint64_t tensorQScaleOffset);

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true}; // isSetFMatrix isSetPadding;
    static constexpr uint64_t KEY_BUF_NUM = 4;
    static constexpr uint64_t QUERY_BUF_NUM = 2;
    static constexpr uint64_t L0_BUF_NUM = 2;

    static constexpr uint32_t KEY_MTE1_MTE2_EVENT = EVENT_ID2;
    // 3510 有 8 个 MTE1_MTE2 event: KEY(2..5) + QUERY(6..7), M_MTE1 用独立 HardEvent 不冲突
    static constexpr uint32_t QUERY_MTE1_MTE2_EVENT = EVENT_ID6; // KEY_MTE1_MTE2_EVENT + KEY_BUF_NUM;
    static constexpr uint32_t M_MTE1_EVENT = EVENT_ID3;

    static constexpr uint32_t MTE2_MTE1_EVENT = EVENT_ID2;
    static constexpr uint32_t MTE1_M_EVENT = EVENT_ID2;
    static constexpr uint32_t FIX_M_EVENT = EVENT_ID2;
    static constexpr uint32_t M_FIX_EVENT = EVENT_ID3;

    static constexpr uint64_t M_BASIC_BLOCK = 256;
    static constexpr uint64_t M_BASIC_BLOCK_SMALL = 128;
    static constexpr uint64_t D_BASIC_BLOCK = 128;

    static constexpr uint64_t M_BASIC_BLOCK_L0 = 256;
    static constexpr uint64_t D_BASIC_BLOCK_L0 = 128;
    static constexpr uint64_t S2_BASIC_BLOCK_L0 = 128;

    static constexpr uint64_t FP8_BLOCK_CUBE = 32;
    static constexpr uint64_t BLOCK_CUBE = 16;
    static constexpr FixpipeConfig QLIV2_CFG_ROW_MAJOR_UB = {
        CO2Layout::ROW_MAJOR,
        // ROW_MAJOR: 使能NZ2ND，输出ND格式; true: 用户指定目的地址是否是UB
        true};

    static constexpr uint64_t QUERY_BUFFER_OFFSET = M_BASIC_BLOCK * D_BASIC_BLOCK;
    static constexpr uint64_t L0AB_BUFFER_OFFSET = M_BASIC_BLOCK_L0 * D_BASIC_BLOCK_L0;
    static constexpr uint64_t L0C_BUFFER_OFFSET = M_BASIC_BLOCK_L0 * S2_BASIC_BLOCK_L0;
    // Key L0 ping-pong is sized by S2, not by the (potentially larger) M block.
    static constexpr uint64_t KEY_L0_BUFFER_OFFSET = S2_BASIC_BLOCK_L0 * D_BASIC_BLOCK_L0;
    // MX qScale L1乒乓缓冲区步长：M基本块 * 固定D基本块 / 32
    static constexpr uint64_t QUERY_SCALE_BUFFER_OFFSET = M_BASIC_BLOCK * D_BASIC_BLOCK / MX_SCALE_GROUP_SIZE;
    // MXFP4打包路径每次32字节搬入/scale对应64个逻辑D元素
    static constexpr uint64_t MX_LOAD_SCALE_ALIGN = MX_SCALE_GROUP_SIZE * FP4_PACK_NUM;

protected:
    __aicore__ inline void Fixp(uint64_t s1gGmOffset, uint64_t s2GmOffset, uint64_t s1gL0RealSize,
                                uint64_t s2L0RealSize, uint64_t s1gL1SizeAlign2G, const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void ComputeL0c(uint64_t s1gL0RealSize, uint64_t s2L0RealSize,
                                      const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void LoadKeyToL0b(uint64_t s2L0Offset, uint64_t s2L1RealSize, uint64_t s2L0RealSize,
                                        const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void LoadQueryToL0a(uint64_t s1gL1Offset, uint64_t s1gL1RealSize, uint64_t s1gL0RealSize,
                                          const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void QueryNd2Nz(uint64_t s1gL1RealSize, uint64_t s1gL1Offset,
                                      const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void KeyNd2Nz(uint64_t s2L1RealSize, uint64_t s2GmOffset, const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                         const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void LoadQScaleToL1(uint64_t s1gL1RealSize, uint64_t s1gGmOffset,
                                          const QLIV2Common::RunInfo &runInfo);
    __aicore__ inline void LoadKScaleToL1(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                          const QLIV2Common::RunInfo &runInfo);
    GlobalTensor<int32_t> blkTableGm_;
    GlobalTensor<K_T> keyGm_;
    GlobalTensor<Q_T> queryGm_;
    GlobalTensor<bfloat16_t> mxKeyScaleGmBf16_;
    GlobalTensor<bfloat16_t> mxQueryScaleGmBf16_;

    TBuf<TPosition::A1> bufQL1_;
    LocalTensor<Q_T> queryL1_;
    TBuf<TPosition::B1> bufKeyL1_;
    LocalTensor<K_T> keyL1_;
    TBuf<TPosition::A1> bufQScaleL1_;
    LocalTensor<SCALE_T> queryScaleL1_;
    TBuf<TPosition::B1> bufKeyScaleL1_;
    LocalTensor<SCALE_T> keyScaleL1_;

    TBuf<TPosition::A2> bufQL0_;
    LocalTensor<L0_Q_T> queryL0_;
    TBuf<TPosition::B2> bufKeyL0_;
    LocalTensor<L0_K_T> keyL0_;

    TBuf<TPosition::CO1> bufL0C_;
    LocalTensor<CL0_T> cL0_;

    TBuf<TPosition::VECCALC> bufUB_;
    LocalTensor<QK_T> mm1ResUB_;

    uint64_t keyL1BufIdx_ = 0;
    uint64_t queryL1Mte2BufIdx_ = 0;
    uint64_t queryL1Mte1BufIdx_ = 0;
    uint64_t l0BufIdx_ = 0;

    bool isKeyCacheValid_ = false; // L1中是否有可复用的数据
    bool keyBlocksContiguous_ = false; // key 0 轴紧凑且物理块连续时可合并 Nd2Nz
    uint64_t keyGmStart_ = 0;      // L1数据对应的GM S2偏移
    uint64_t keyLoadedSize_ = 0;   // L1中实际加载的S2元素数量
    uint64_t s2BasicBlock_ = 128;
    uint64_t qkHeadDim_ = 128;  // Q/K单行GM搬入宽度；MXFP4为打包后的headDim/2，其他场景为headDim
    uint64_t scaleHeadDim_ = 4; // MX scale单行元素数，即headDim/32，MXFP8/MXFP4共用
    uint64_t keyBufferOffset_ = 16384;    // Key L1乒乓缓冲区步长，s2BasicBlock_ * D_BASIC_BLOCK
    uint64_t keyScaleBufferOffset_ = 512; // Key scale L1乒乓缓冲区步长，s2BasicBlock_ * D_BASIC_BLOCK / 32

    ConstInfo constInfo_;
    uint64_t queryBufferOffset_ = 0;
    uint64_t l0abBufferOffset_ = 0;
    uint64_t l0cBufferOffset_ = 0;
    uint64_t queryScaleBufferOffset = 0;

private:
    static constexpr bool PAGE_ATTENTION = QLIV2T::pageAttention;
    static constexpr bool IS_MX = QLIV2T::isMx;
    static constexpr bool IS_MXFP4 = QLIV2T::isMxFp4;
};

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::InitParams(const ConstInfo &constInfo)
{
    constInfo_ = constInfo;
    s2BasicBlock_ = constInfo_.useS2Block256 ? 256 : 128;
    qkHeadDim_ = constInfo_.headDim;
    if constexpr (IS_MXFP4) {
        qkHeadDim_ = constInfo_.headDim / FP4_PACK_NUM;
    }
    keyBlocksContiguous_ = (constInfo_.keyStride0 == constInfo_.kCacheBlockSize * qkHeadDim_);
    scaleHeadDim_ = constInfo_.headDim / MX_SCALE_GROUP_SIZE;
    keyBufferOffset_ = s2BasicBlock_ * D_BASIC_BLOCK;
    keyScaleBufferOffset_ = s2BasicBlock_ * D_BASIC_BLOCK / MX_SCALE_GROUP_SIZE;
    queryBufferOffset_ = constInfo_.mBaseSizeMax * D_BASIC_BLOCK;
    l0abBufferOffset_ = constInfo_.mBaseSizeMax * D_BASIC_BLOCK_L0;
    l0cBufferOffset_ = constInfo_.mBaseSizeMax * S2_BASIC_BLOCK_L0;
    queryScaleBufferOffset = constInfo_.mBaseSizeMax * D_BASIC_BLOCK / MX_SCALE_GROUP_SIZE;
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(bufUB_, 2 * CeilDiv(constInfo_.mBaseSizeMax, 2) * constInfo_.s2BaseSize * sizeof(QK_T));
    // 大小：2(开dB) * 2 * 64 * 128 * 4 = 128KB
    mm1ResUB_ = bufUB_.Get<QK_T>();
    pipe->InitBuffer(bufQL1_, QUERY_BUF_NUM * constInfo_.mBaseSizeMax * D_BASIC_BLOCK * sizeof(Q_T));
    queryL1_ = bufQL1_.Get<Q_T>();
    pipe->InitBuffer(bufKeyL1_, KEY_BUF_NUM * keyBufferOffset_ * sizeof(K_T));
    keyL1_ = bufKeyL1_.Get<K_T>();
    if constexpr (IS_MX) {
        pipe->InitBuffer(bufQScaleL1_, QUERY_BUF_NUM * queryScaleBufferOffset * sizeof(SCALE_T));
        queryScaleL1_ = bufQScaleL1_.Get<SCALE_T>();
        pipe->InitBuffer(bufKeyScaleL1_, KEY_BUF_NUM * keyScaleBufferOffset_ * sizeof(SCALE_T));
        keyScaleL1_ = bufKeyScaleL1_.Get<SCALE_T>();
    }

    if (constInfo_.s1BaseSize == 4U && constInfo_.gSize == 32U && constInfo_.useS2Block256) {
        // T=4 N=256 fast path: Q_L0 needs only 1x(128x128), freeing L0B for 2x(256x128) = 64KB!
        pipe->InitBuffer(bufQL0_, 128U * D_BASIC_BLOCK_L0 * sizeof(L0_Q_T));
        queryL0_ = bufQL0_.Get<L0_Q_T>();
        pipe->InitBuffer(bufKeyL0_, L0_BUF_NUM * D_BASIC_BLOCK_L0 * 256U * sizeof(L0_K_T));
        keyL0_ = bufKeyL0_.Get<L0_K_T>();
    } else {
        pipe->InitBuffer(bufQL0_, L0_BUF_NUM * constInfo_.mBaseSizeMax * D_BASIC_BLOCK_L0 * sizeof(L0_Q_T));
        queryL0_ = bufQL0_.Get<L0_Q_T>();
        pipe->InitBuffer(bufKeyL0_, L0_BUF_NUM * D_BASIC_BLOCK_L0 * S2_BASIC_BLOCK_L0 * sizeof(L0_K_T));
        keyL0_ = bufKeyL0_.Get<L0_K_T>();
    }

    pipe->InitBuffer(bufL0C_, L0_BUF_NUM * constInfo_.mBaseSizeMax * S2_BASIC_BLOCK_L0 * sizeof(float));
    cL0_ = bufL0C_.Get<CL0_T>();
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::InitMm1GlobalTensor(const GlobalTensor<int32_t> &blkTableGm,
                                                                const GlobalTensor<K_T> &keyGm,
                                                                const GlobalTensor<Q_T> &queryGm,
                                                                const GlobalTensor<bfloat16_t> &keyScaleGmBf16,
                                                                const GlobalTensor<bfloat16_t> &queryScaleGmBf16)
{
    blkTableGm_ = blkTableGm;
    keyGm_ = keyGm;
    queryGm_ = queryGm;
    if constexpr (IS_MX) {
        mxKeyScaleGmBf16_ = keyScaleGmBf16;
        mxQueryScaleGmBf16_ = queryScaleGmBf16;
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::ComputeMm1(const QLIV2Common::RunInfo &runInfo)
{
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT +
                                                                          runInfo.loop % 2);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
        QLIV2Common::ConstInfo::CROSS_VC_EVENT + runInfo.loop % 2 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    uint64_t s2GmBaseOffset = runInfo.s2Idx * constInfo_.s2BaseSize;
    uint64_t s1gProcessSize = runInfo.actMBaseSize;
    uint64_t s2ProcessSize = runInfo.actualSingleProcessSInnerSize;
    if (s2BasicBlock_ == 128) {
        for (uint64_t s2GmOffset = 0; s2GmOffset < s2ProcessSize; s2GmOffset += s2BasicBlock_) {
            WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keyL1BufIdx_ % KEY_BUF_NUM);
            uint64_t s2L1RealSize =
                s2GmOffset + s2BasicBlock_ > s2ProcessSize ? s2ProcessSize - s2GmOffset : s2BasicBlock_;
            if (PAGE_ATTENTION) {
                KeyNd2NzForPA(s2L1RealSize, s2GmBaseOffset + s2GmOffset, runInfo);
                if constexpr (IS_MX) {
                    // MX: PA路径需要绝对偏移
                    LoadKScaleToL1(s2L1RealSize, s2GmBaseOffset + s2GmOffset, runInfo);
                }
            } else {
                KeyNd2Nz(s2L1RealSize, s2GmOffset, runInfo);
                if constexpr (IS_MX) {
                    // MX: 非PA路径只传循环内相对偏移（tensorKeyScaleOffset 已含 s2GmBaseOffset）
                    LoadKScaleToL1(s2L1RealSize, s2GmOffset, runInfo);
                }
            }

            // P6: 首次 S2 块的 query 分支会在本迭代稍后发同一个 MTE2_MTE1 握手，
            // set_flag 排在此前所有 MTE2 之后，因此这一对可省；其余迭代保留。
            if (!(runInfo.isFirstS2InnerLoop && s2GmOffset == 0)) {
                SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
            }
            // s1gProcessSize当前必定不会超过2倍的s1g basic block
            for (uint64_t s1gGmOffset = 0; s1gGmOffset < s1gProcessSize; s1gGmOffset += constInfo_.mBaseSizeMax) {
                uint64_t s1gL1RealSize = s1gGmOffset + constInfo_.mBaseSizeMax > s1gProcessSize ?
                                             s1gProcessSize - s1gGmOffset :
                                             constInfo_.mBaseSizeMax;
                uint64_t s1gL1SizeAlign2G = CeilAlign(s1gL1RealSize, 2 * constInfo_.gSize);
                uint64_t s1gL1SizeAlign = CeilAlign(s1gL1SizeAlign2G, BLOCK_CUBE);
                if (runInfo.isFirstS2InnerLoop && s2GmOffset == 0) {
                    queryL1Mte2BufIdx_++;
                    queryL1Mte1BufIdx_ = queryL1Mte2BufIdx_;
                    WaitFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + queryL1Mte2BufIdx_ % QUERY_BUF_NUM);
                    QueryNd2Nz(s1gL1RealSize, s1gGmOffset, runInfo);
                    if constexpr (IS_MX) {
                        LoadQScaleToL1(s1gL1RealSize, s1gGmOffset, runInfo);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                    WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                    // Hoist LoadQueryToL0a ONCE into queryL0_[0] for the entire s2 loop!
                    if (s1gProcessSize <= constInfo_.mBaseSizeMax) {
                        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        LoadQueryToL0a(0, s1gL1SizeAlign, s1gL1SizeAlign, runInfo);
                        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);
                    }
                } else {
                    queryL1Mte1BufIdx_ =
                        queryL1Mte2BufIdx_ - (CeilDiv(s1gProcessSize, constInfo_.mBaseSizeMax) - 1 - (s1gGmOffset > 0));
                }
                for (uint64_t s2L1Offset = 0; s2L1Offset < s2L1RealSize; s2L1Offset += S2_BASIC_BLOCK_L0) {
                    uint64_t s2L0RealSize =
                        s2L1Offset + S2_BASIC_BLOCK_L0 > s2L1RealSize ? s2L1RealSize - s2L1Offset : S2_BASIC_BLOCK_L0;
                    for (uint64_t s1gL1Offset = 0; s1gL1Offset < s1gL1SizeAlign;
                         s1gL1Offset += constInfo_.mBaseSizeMax) {
                        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        uint64_t s1gL0RealSize = s1gL1Offset + constInfo_.mBaseSizeMax > s1gL1SizeAlign ?
                                                     s1gL1SizeAlign - s1gL1Offset :
                                                     constInfo_.mBaseSizeMax;
                        if (s1gProcessSize > constInfo_.mBaseSizeMax) {
                            LoadQueryToL0a(s1gL1Offset, s1gL1SizeAlign, s1gL0RealSize, runInfo);
                        }
                        LoadKeyToL0b(s2L1Offset, s2L1RealSize, s2L0RealSize, runInfo);

                        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0BufIdx_ % L0_BUF_NUM);

                        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        ComputeL0c(s1gL0RealSize, s2L0RealSize, runInfo);

                        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);

                        Fixp(s1gGmOffset + s1gL1Offset, s2GmOffset + s2L1Offset, s1gL0RealSize, s2L0RealSize,
                             s1gL1SizeAlign2G, runInfo);
                        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        l0BufIdx_++;
                    }
                }
                if (s2GmOffset + s2BasicBlock_ >= s2ProcessSize && runInfo.isLastS2InnerLoop) {
                    SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + queryL1Mte1BufIdx_ % QUERY_BUF_NUM);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keyL1BufIdx_ % KEY_BUF_NUM);
            keyL1BufIdx_++;
        }
    } else if (s2BasicBlock_ == 256) {
        // 第一个s2循环 keycache置为false
        if (runInfo.isFirstS2InnerLoop) {
            isKeyCacheValid_ = false;
        }
        for (uint64_t s2GmOffset = 0; s2GmOffset < s2ProcessSize; s2GmOffset += s2BasicBlock_) {
            // 缓存命中不需要进行key的搬运
            bool keyCacheHit = isKeyCacheValid_ && (s2GmBaseOffset >= keyGmStart_) &&
                               (s2GmBaseOffset + s2ProcessSize <= keyGmStart_ + keyLoadedSize_);
            if (!keyCacheHit) {
                WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keyL1BufIdx_ % KEY_BUF_NUM);
                // 缓存未命中，需要从GM搬到L1 min（256, 剩余s2）
                uint64_t s2TotalRemainNum = runInfo.actS2Size - s2GmBaseOffset;
                uint64_t s2L1LoadSize = (s2TotalRemainNum < s2BasicBlock_) ? s2TotalRemainNum : s2BasicBlock_;
                if (PAGE_ATTENTION) {
                    KeyNd2NzForPA(s2L1LoadSize, s2GmBaseOffset + s2GmOffset, runInfo);
                    if constexpr (IS_MX) {
                        LoadKScaleToL1(s2L1LoadSize, s2GmBaseOffset + s2GmOffset, runInfo);
                    }
                } else {
                    KeyNd2Nz(s2L1LoadSize, s2GmOffset, runInfo);
                    if constexpr (IS_MX) {
                        LoadKScaleToL1(s2L1LoadSize, s2GmOffset, runInfo);
                    }
                }

                // P6: 首次 S2 块的 query 分支稍后会发同一个握手，这一对可省。
                if (!(runInfo.isFirstS2InnerLoop && s2GmOffset == 0)) {
                    SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                    WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                }

                isKeyCacheValid_ = true;
                keyGmStart_ = s2GmBaseOffset;
                keyLoadedSize_ = s2L1LoadSize;
            }
            uint64_t l1S2Offset = s2GmBaseOffset - keyGmStart_;
            uint64_t l1TotalSize = keyLoadedSize_;
            // s1gProcessSize当前必定不会超过2倍的s1g basic block
            for (uint64_t s1gGmOffset = 0; s1gGmOffset < s1gProcessSize; s1gGmOffset += constInfo_.mBaseSizeMax) {
                uint64_t s1gL1RealSize = s1gGmOffset + constInfo_.mBaseSizeMax > s1gProcessSize ?
                                             s1gProcessSize - s1gGmOffset :
                                             constInfo_.mBaseSizeMax;
                uint64_t s1gL1SizeAlign2G = CeilAlign(s1gL1RealSize, 2 * constInfo_.gSize);
                uint64_t s1gL1SizeAlign = CeilAlign(s1gL1SizeAlign2G, BLOCK_CUBE);
                if (runInfo.isFirstS2InnerLoop && s2GmOffset == 0) {
                    queryL1Mte2BufIdx_++;
                    queryL1Mte1BufIdx_ = queryL1Mte2BufIdx_;
                    WaitFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + queryL1Mte2BufIdx_ % QUERY_BUF_NUM);
                    QueryNd2Nz(s1gL1RealSize, s1gGmOffset, runInfo);
                    if constexpr (IS_MX) {
                        LoadQScaleToL1(s1gL1RealSize, s1gGmOffset, runInfo);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                    WaitFlag<HardEvent::MTE2_MTE1>(MTE2_MTE1_EVENT);
                    // Hoist LoadQueryToL0a ONCE into queryL0_[0] for the entire s2 loop!
                    if (s1gProcessSize <= constInfo_.mBaseSizeMax) {
                        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        LoadQueryToL0a(0, s1gL1SizeAlign, s1gL1SizeAlign, runInfo);
                        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);
                    }
                } else {
                    queryL1Mte1BufIdx_ =
                        queryL1Mte2BufIdx_ - (CeilDiv(s1gProcessSize, constInfo_.mBaseSizeMax) - 1 - (s1gGmOffset > 0));
                }
                uint64_t s2Boundry = l1S2Offset + s2ProcessSize;
                for (uint64_t s2L1Offset = l1S2Offset; s2L1Offset < s2Boundry; s2L1Offset += S2_BASIC_BLOCK_L0) {
                    uint64_t s2L0RealSize = s2L1Offset + S2_BASIC_BLOCK_L0 > l1S2Offset + s2ProcessSize ?
                                                l1S2Offset + s2ProcessSize - s2L1Offset :
                                                S2_BASIC_BLOCK_L0;
                    for (uint64_t s1gOffset = 0; s1gOffset < s1gL1SizeAlign; s1gOffset += constInfo_.mBaseSizeMax) {
                        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        uint64_t s1gL0RealSize = s1gOffset + constInfo_.mBaseSizeMax > s1gL1SizeAlign ?
                                                     s1gL1SizeAlign - s1gOffset :
                                                     constInfo_.mBaseSizeMax;
                        if (s1gProcessSize > constInfo_.mBaseSizeMax) {
                            LoadQueryToL0a(s1gOffset, s1gL1SizeAlign, s1gL0RealSize, runInfo);
                        }
                        LoadKeyToL0b(s2L1Offset, l1TotalSize, s2L0RealSize, runInfo);

                        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0BufIdx_ % L0_BUF_NUM);

                        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        ComputeL0c(s1gL0RealSize, s2L0RealSize, runInfo);

                        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0BufIdx_ % L0_BUF_NUM);

                        Fixp(s1gGmOffset + s1gOffset, (s2L1Offset - l1S2Offset), s1gL0RealSize, s2L0RealSize,
                             s1gL1SizeAlign2G, runInfo);
                        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0BufIdx_ % L0_BUF_NUM);
                        l0BufIdx_++;
                    }
                }
                if (s2GmOffset + s2BasicBlock_ >= s2ProcessSize && runInfo.isLastS2InnerLoop) {
                    SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + queryL1Mte1BufIdx_ % QUERY_BUF_NUM);
                }
            }
            bool l1FullyUsed = (s2GmBaseOffset + s2ProcessSize >= keyGmStart_ + keyLoadedSize_);
            if (l1FullyUsed || runInfo.isLastS2InnerLoop) {
                SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + keyL1BufIdx_ % KEY_BUF_NUM);
                keyL1BufIdx_++;
                isKeyCacheValid_ = false;
            }
        }
    }

    CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_CV_EVENT +
                                                                         runInfo.loop % 2);
    CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
        QLIV2Common::ConstInfo::CROSS_CV_EVENT + runInfo.loop % 2 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::KeyNd2Nz(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                                     const QLIV2Common::RunInfo &runInfo)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = s2L1RealSize; // 行数
    nd2nzPara.dValue = qkHeadDim_;
    nd2nzPara.srcDValue = qkHeadDim_;
    nd2nzPara.dstNzC0Stride = CeilAlign(s2L1RealSize, (uint64_t)BLOCK_CUBE); // 对齐到16 单位block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    // 默认一块buf最多放两份
    DataCopy(keyL1_[(keyL1BufIdx_ % KEY_BUF_NUM) * keyBufferOffset_],
             keyGm_[runInfo.tensorKeyOffset + s2GmOffset * qkHeadDim_], nd2nzPara);
}

// blkNum, blkSize, N2, D
template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                                          const QLIV2Common::RunInfo &runInfo)
{
    uint64_t s2L1Offset = 0;
    while (s2L1Offset < s2L1RealSize) {
        uint64_t s2BlkId = (s2L1Offset + s2GmOffset) / constInfo_.kCacheBlockSize;
        uint64_t s2BlkOffset = (s2L1Offset + s2GmOffset) % constInfo_.kCacheBlockSize;
        uint64_t curPhyBlk =
            static_cast<uint64_t>(blkTableGm_.GetValue(runInfo.bIdx * constInfo_.maxBlockNumPerBatch + s2BlkId));
        uint64_t keyGmOffset = curPhyBlk * constInfo_.keyStride0 + s2BlkOffset * qkHeadDim_;

        uint64_t s2Mte2Size = s2L1RealSize - s2L1Offset;
        s2Mte2Size = s2BlkOffset + s2Mte2Size >= constInfo_.kCacheBlockSize ? constInfo_.kCacheBlockSize - s2BlkOffset :
                                                                              s2Mte2Size;
        // 相邻逻辑 block 映射到连续物理 block 时合并为一次 Nd2Nz（最多到 s2L1RealSize），
        // 降低 MTE2 小粒度搬运指令数；仅在 key 0 轴紧凑且本次还有剩余行时尝试。
        if (keyBlocksContiguous_ && s2L1Offset + s2Mte2Size < s2L1RealSize) {
            while (s2BlkOffset + s2Mte2Size == constInfo_.kCacheBlockSize &&
                   s2L1Offset + s2Mte2Size < s2L1RealSize) {
                uint64_t nextBlkNum = (s2BlkOffset + s2Mte2Size) / constInfo_.kCacheBlockSize;
                uint64_t nextPhyBlk = static_cast<uint64_t>(
                    blkTableGm_.GetValue(runInfo.bIdx * constInfo_.maxBlockNumPerBatch + s2BlkId + nextBlkNum));
                if (nextPhyBlk != curPhyBlk + nextBlkNum) {
                    break;
                }
                uint64_t s2RemainSize = s2L1RealSize - (s2L1Offset + s2Mte2Size);
                s2Mte2Size += (s2RemainSize < constInfo_.kCacheBlockSize) ? s2RemainSize : constInfo_.kCacheBlockSize;
            }
        }
        Nd2NzParams nd2nzPara;
        nd2nzPara.ndNum = 1;
        nd2nzPara.nValue = s2Mte2Size; // 行数
        nd2nzPara.dValue = qkHeadDim_;
        nd2nzPara.srcDValue = qkHeadDim_;
        nd2nzPara.dstNzC0Stride = CeilAlign(s2L1RealSize, (uint64_t)BLOCK_CUBE); // 对齐到16 单位block
        nd2nzPara.dstNzNStride = 1;
        nd2nzPara.srcNdMatrixStride = 0;
        nd2nzPara.dstNzMatrixStride = 0;
        DataCopy(keyL1_[(keyL1BufIdx_ % KEY_BUF_NUM) * keyBufferOffset_ + s2L1Offset * FP8_BLOCK_CUBE],
                 keyGm_[keyGmOffset], nd2nzPara);

        s2L1Offset += s2Mte2Size;
    }
}

// batch, s1, n2, g, d
template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::QueryNd2Nz(uint64_t s1gL1RealSize, uint64_t s1gGmOffset,
                                                       const QLIV2Common::RunInfo &runInfo)
{
    uint64_t dstNzC0Stride = CeilAlign(s1gL1RealSize, constInfo_.gSize * 2);
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = s1gL1RealSize; // 行数
    nd2nzPara.dValue = qkHeadDim_;
    nd2nzPara.srcDValue = qkHeadDim_;
    nd2nzPara.dstNzC0Stride = CeilAlign(dstNzC0Stride, (uint64_t)BLOCK_CUBE);
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    // 默认一块buf最多放两份
    DataCopy(queryL1_[(queryL1Mte2BufIdx_ % QUERY_BUF_NUM) * queryBufferOffset_],
             queryGm_[runInfo.tensorQueryOffset + s1gGmOffset * qkHeadDim_], nd2nzPara);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::LoadQScaleToL1(uint64_t s1gL1RealSize, uint64_t s1gGmOffset,
                                                           const QLIV2Common::RunInfo &runInfo)
{
    uint64_t scaleOffsetInBuf = (queryL1Mte2BufIdx_ % QUERY_BUF_NUM) * queryScaleBufferOffset;
    LocalTensor<bfloat16_t> scaleL1 = queryScaleL1_[scaleOffsetInBuf].template ReinterpretCast<bfloat16_t>();
    uint32_t scalePerToken = scaleHeadDim_;
    Dn2NzParams dn2Nzparam;
    dn2Nzparam.dnNum = 1;
    dn2Nzparam.nValue = scalePerToken / FP8_TWO;
    dn2Nzparam.dValue = s1gL1RealSize;
    dn2Nzparam.srcDnMatrixStride = 0;
    dn2Nzparam.srcDValue = scalePerToken / FP8_TWO;
    dn2Nzparam.dstNzC0Stride = scalePerToken / FP8_TWO;
    dn2Nzparam.dstNzNStride = 1;
    dn2Nzparam.dstNzMatrixStride = 0;
    uint64_t gmOffset = runInfo.tensorQScaleOffset + s1gGmOffset * scalePerToken;
    DataCopy(scaleL1, mxQueryScaleGmBf16_[gmOffset / FP8_TWO], dn2Nzparam);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::LoadKScaleToL1(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                                           const QLIV2Common::RunInfo &runInfo)
{
    uint64_t scaleOffsetInBuf = (keyL1BufIdx_ % KEY_BUF_NUM) * keyScaleBufferOffset_;
    LocalTensor<bfloat16_t> scaleL1 = keyScaleL1_[scaleOffsetInBuf].template ReinterpretCast<bfloat16_t>();
    uint32_t scalePerToken = scaleHeadDim_;

    if constexpr (PAGE_ATTENTION) {
        uint64_t s2L1Offset = 0;
        while (s2L1Offset < s2L1RealSize) {
            uint64_t s2BlkId = (s2L1Offset + s2GmOffset) / constInfo_.kCacheBlockSize;
            uint64_t s2BlkOffset = (s2L1Offset + s2GmOffset) % constInfo_.kCacheBlockSize;
            uint64_t physicalBlkId = blkTableGm_.GetValue(runInfo.bIdx * constInfo_.maxBlockNumPerBatch + s2BlkId);
            // kScale GM偏移：physicalBlkId * stride0 + s2BlkOffset * scalePerToken
            uint64_t gmOffset = static_cast<uint64_t>(physicalBlkId) * constInfo_.keyDequantScaleStride0 + s2BlkOffset * scalePerToken;

            uint64_t s2Mte2Size = s2L1RealSize - s2L1Offset;
            s2Mte2Size = s2BlkOffset + s2Mte2Size >= constInfo_.kCacheBlockSize ?
                             constInfo_.kCacheBlockSize - s2BlkOffset :
                             s2Mte2Size;
            // Merge contiguous physical blocks for MX kScale too!
            if ((constInfo_.keyDequantScaleStride0 == constInfo_.kCacheBlockSize * scalePerToken) &&
                s2L1Offset + s2Mte2Size < s2L1RealSize) {
                while (s2BlkOffset + s2Mte2Size == constInfo_.kCacheBlockSize &&
                       s2L1Offset + s2Mte2Size < s2L1RealSize) {
                    uint64_t nextBlkNum = (s2BlkOffset + s2Mte2Size) / constInfo_.kCacheBlockSize;
                    uint64_t nextPhyBlk = static_cast<uint64_t>(
                        blkTableGm_.GetValue(runInfo.bIdx * constInfo_.maxBlockNumPerBatch + s2BlkId + nextBlkNum));
                    if (nextPhyBlk != physicalBlkId + nextBlkNum) {
                        break;
                    }
                    uint64_t s2RemainSize = s2L1RealSize - (s2L1Offset + s2Mte2Size);
                    s2Mte2Size +=
                        (s2RemainSize < constInfo_.kCacheBlockSize) ? s2RemainSize : constInfo_.kCacheBlockSize;
                }
            }

            Dn2NzParams dn2Nzparam;
            dn2Nzparam.dnNum = 1;
            dn2Nzparam.nValue = scalePerToken / FP8_TWO;
            dn2Nzparam.dValue = s2Mte2Size;
            dn2Nzparam.srcDnMatrixStride = 0;
            dn2Nzparam.srcDValue = scalePerToken / FP8_TWO;
            dn2Nzparam.dstNzC0Stride = scalePerToken / FP8_TWO;
            dn2Nzparam.dstNzNStride = 1;
            dn2Nzparam.dstNzMatrixStride = 0;
            DataCopy(scaleL1[s2L1Offset * scalePerToken / FP8_TWO], mxKeyScaleGmBf16_[gmOffset / FP8_TWO], dn2Nzparam);

            s2L1Offset += s2Mte2Size;
        }
    } else {
        Dn2NzParams dn2Nzparam;
        dn2Nzparam.dnNum = 1;
        dn2Nzparam.nValue = scalePerToken / FP8_TWO;
        dn2Nzparam.dValue = s2L1RealSize;
        dn2Nzparam.srcDnMatrixStride = 0;
        dn2Nzparam.srcDValue = scalePerToken / FP8_TWO;
        dn2Nzparam.dstNzC0Stride = scalePerToken / FP8_TWO;
        dn2Nzparam.dstNzNStride = 1;
        dn2Nzparam.dstNzMatrixStride = 0;
        uint64_t gmOffset = runInfo.tensorKeyScaleOffset + s2GmOffset * scalePerToken;
        DataCopy(scaleL1, mxKeyScaleGmBf16_[gmOffset / FP8_TWO], dn2Nzparam);
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::LoadQueryToL0a(uint64_t s1gL1Offset, uint64_t s1gL1RealSize,
                                                           uint64_t s1gL0RealSize, const QLIV2Common::RunInfo &runInfo)
{
    LoadData2DParamsV2 loadData2DParamsV2;
    loadData2DParamsV2.mStartPosition = CeilDiv(s1gL1Offset, BLOCK_CUBE);
    loadData2DParamsV2.kStartPosition = 0;
    loadData2DParamsV2.mStep = CeilDiv(s1gL0RealSize, BLOCK_CUBE);
    loadData2DParamsV2.kStep =
        IS_MXFP4 ? constInfo_.headDim / MX_LOAD_SCALE_ALIGN : CeilDiv(constInfo_.headDim, FP8_BLOCK_CUBE);
    loadData2DParamsV2.srcStride = CeilDiv(s1gL1RealSize, BLOCK_CUBE);
    loadData2DParamsV2.dstStride = CeilDiv(s1gL0RealSize, BLOCK_CUBE);
    loadData2DParamsV2.ifTranspose = false;

    if constexpr (IS_MX) {
        // MX: 使用LoadData Mx变体，同时加载数据和scale到L0
        LoadData2DMxParams loadDataMxParams;
        loadDataMxParams.xStartPosition = CeilDiv(s1gL1Offset, BLOCK_CUBE);
        loadDataMxParams.yStartPosition = 0;
        loadDataMxParams.xStep = CeilDiv(s1gL0RealSize, BLOCK_CUBE);
        loadDataMxParams.yStep = scaleHeadDim_ / FP8_TWO;
        loadDataMxParams.srcStride = loadDataMxParams.yStep;
        loadDataMxParams.dstStride = loadDataMxParams.yStep;

        uint64_t queryDataOffsetInBuf = (queryL1Mte1BufIdx_ % QUERY_BUF_NUM) * queryBufferOffset_;
        uint64_t queryScaleOffsetInBuf = (queryL1Mte1BufIdx_ % QUERY_BUF_NUM) * queryScaleBufferOffset;
        uint64_t qL0Slot = (runInfo.actMBaseSize <= constInfo_.mBaseSizeMax) ? 0ULL : (l0BufIdx_ % L0_BUF_NUM);
        LocalTensor<L0_Q_T> queryL0Tensor = queryL0_[qL0Slot * l0abBufferOffset_];
        LocalTensor<fp8_e8m0_t> queryScaleL1Tensor =
            queryScaleL1_[queryScaleOffsetInBuf].template ReinterpretCast<fp8_e8m0_t>();
        if constexpr (IS_MXFP4) {
            // MXFP4: Q data本身按E2M1参与计算，而queryL1_是uint8_t类型
            LocalTensor<MX_DATA_SRC_T> queryL1MxTensor =
                queryL1_[queryDataOffsetInBuf].template ReinterpretCast<MX_DATA_SRC_T>();
            LoadData(queryL0Tensor, queryL1MxTensor, queryScaleL1Tensor, loadData2DParamsV2, loadDataMxParams);
        } else {
            LocalTensor<MX_DATA_SRC_T> queryL1MxTensor = queryL1_[queryDataOffsetInBuf];
            LoadData(queryL0Tensor, queryL1MxTensor, queryScaleL1Tensor, loadData2DParamsV2, loadDataMxParams);
        }
    } else {
        uint64_t qL0Slot = (runInfo.actMBaseSize <= constInfo_.mBaseSizeMax) ? 0ULL : (l0BufIdx_ % L0_BUF_NUM);
        LoadData(queryL0_[qL0Slot * l0abBufferOffset_],
                 queryL1_[(queryL1Mte1BufIdx_ % QUERY_BUF_NUM) * queryBufferOffset_], loadData2DParamsV2);
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::LoadKeyToL0b(uint64_t s2L1Offset, uint64_t s2L1RealSize,
                                                         uint64_t s2L0RealSize, const QLIV2Common::RunInfo &runInfo)
{
    LoadData2DParamsV2 loadData2DParamsV2;
    loadData2DParamsV2.mStartPosition = CeilDiv(s2L1Offset, BLOCK_CUBE);
    loadData2DParamsV2.kStartPosition = 0;
    loadData2DParamsV2.mStep = CeilDiv(s2L0RealSize, BLOCK_CUBE);
    loadData2DParamsV2.kStep =
        IS_MXFP4 ? constInfo_.headDim / MX_LOAD_SCALE_ALIGN : CeilDiv(constInfo_.headDim, FP8_BLOCK_CUBE);
    loadData2DParamsV2.srcStride = CeilDiv(s2L1RealSize, BLOCK_CUBE);
    loadData2DParamsV2.dstStride = CeilDiv(s2L0RealSize, BLOCK_CUBE);
    loadData2DParamsV2.ifTranspose = false;

    if constexpr (IS_MX) {
        // MX: 使用LoadData Mx变体，同时加载数据和scale到L0
        LoadData2DMxParams loadDataMxParams;
        loadDataMxParams.xStartPosition = CeilDiv(s2L1Offset, BLOCK_CUBE);
        loadDataMxParams.yStartPosition = 0;
        loadDataMxParams.xStep = CeilDiv(s2L0RealSize, BLOCK_CUBE);
        loadDataMxParams.yStep = scaleHeadDim_ / FP8_TWO;
        loadDataMxParams.srcStride = loadDataMxParams.yStep;
        loadDataMxParams.dstStride = loadDataMxParams.yStep;

        uint64_t keyDataOffsetInBuf = (keyL1BufIdx_ % KEY_BUF_NUM) * keyBufferOffset_;
        uint64_t keyScaleOffsetInBuf = (keyL1BufIdx_ % KEY_BUF_NUM) * keyScaleBufferOffset_;
        LocalTensor<L0_K_T> keyL0Tensor = keyL0_[(l0BufIdx_ % L0_BUF_NUM) * KEY_L0_BUFFER_OFFSET];
        LocalTensor<fp8_e8m0_t> keyScaleL1Tensor =
            keyScaleL1_[keyScaleOffsetInBuf].template ReinterpretCast<fp8_e8m0_t>();
        if constexpr (IS_MXFP4) {
            LocalTensor<MX_DATA_SRC_T> keyL1MxTensor =
                keyL1_[keyDataOffsetInBuf].template ReinterpretCast<MX_DATA_SRC_T>();
            LoadData(keyL0Tensor, keyL1MxTensor, keyScaleL1Tensor, loadData2DParamsV2, loadDataMxParams);
        } else {
            LocalTensor<MX_DATA_SRC_T> keyL1MxTensor = keyL1_[keyDataOffsetInBuf];
            LoadData(keyL0Tensor, keyL1MxTensor, keyScaleL1Tensor, loadData2DParamsV2, loadDataMxParams);
        }
    } else {
        LoadData(keyL0_[(l0BufIdx_ % L0_BUF_NUM) * KEY_L0_BUFFER_OFFSET],
                 keyL1_[(keyL1BufIdx_ % KEY_BUF_NUM) * keyBufferOffset_], loadData2DParamsV2);
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::ComputeL0c(uint64_t s1gL0RealSize, uint64_t s2L0RealSize,
                                                       const QLIV2Common::RunInfo &runInfo)
{
    MmadParams mmadParams;
    mmadParams.m = CeilAlign(s1gL0RealSize, BLOCK_CUBE);
    mmadParams.n = s2L0RealSize;
    mmadParams.k = constInfo_.headDim;
    mmadParams.cmatrixInitVal = true;
    mmadParams.cmatrixSource = false;
    uint64_t qL0Slot = (runInfo.actMBaseSize <= constInfo_.mBaseSizeMax) ? 0ULL : (l0BufIdx_ % L0_BUF_NUM);
    LocalTensor<L0_Q_T> queryL0Tensor = queryL0_[qL0Slot * l0abBufferOffset_];
    LocalTensor<L0_K_T> keyL0Tensor = keyL0_[(l0BufIdx_ % L0_BUF_NUM) * KEY_L0_BUFFER_OFFSET];
    Mmad(cL0_[(l0BufIdx_ % L0_BUF_NUM) * l0cBufferOffset_], queryL0Tensor, keyL0Tensor, mmadParams);
    if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
        PipeBarrier<PIPE_M>();
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::Fixp(uint64_t s1gGmOffset, uint64_t s2GmOffset, uint64_t s1gL0RealSize,
                                                 uint64_t s2L0RealSize, uint64_t s1gSizeAlign2G,
                                                 const QLIV2Common::RunInfo &runInfo)
{
    SetFlag<HardEvent::M_FIX>(M_FIX_EVENT + l0BufIdx_ % L0_BUF_NUM);
    WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT + l0BufIdx_ % L0_BUF_NUM);

    if constexpr (std::is_same_v<QK_T, float> || std::is_same_v<QK_T, int32_t>) {
        // s1gL0RealSize：2*gSize(128)对齐, 最大256
        // s2L0RealSize <= S2_BASIC_BLOCK_L0, 未约束
        uint32_t nSize = (s2L0RealSize + 7) >> 3 << 3; // 32B对齐
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        uint32_t fullSrcStride = (s1gL0RealSize + 1) >> 1 << 1; // 已16对齐
        fixpipeParams.srcStride = fullSrcStride;
        fixpipeParams.dstStride = UB_BANK_DEPTH_STRIDE / sizeof(QK_T); // 落到同一个bank

        if constexpr (QLIV2T::fixpipeF32Relu) {
            // Hardware ReLU in Fixpipe (cannot combine with dualDstCtl=1 -> 2 subBlock calls)
            fixpipeParams.mSize = s1gSizeAlign2G / 2;
            fixpipeParams.dualDstCtl = 0;
            fixpipeParams.reluEn = true;
            if (nSize <= (256 / sizeof(float))) {
                fixpipeParams.nSize = nSize;
                fixpipeParams.params.ndNum = 1;
                fixpipeParams.params.srcNdStride = 0;
                fixpipeParams.params.dstNdStride = 0;
            } else {
                fixpipeParams.nSize = S2_BASIC_BLOCK_L0 / 2;
                fixpipeParams.params.ndNum = 2;
                fixpipeParams.params.srcNdStride = ((fullSrcStride + 15) / 16) * fixpipeParams.nSize;
                fixpipeParams.params.dstNdStride = constInfo_.s2BaseSize * constInfo_.mBaseSizeMax / 2;
            }
            fixpipeParams.subBlockId = 0;
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[(runInfo.loop % 2) * constInfo_.s2BaseSize / 2],
                cL0_[(l0BufIdx_ % L0_BUF_NUM) * l0cBufferOffset_], fixpipeParams);
            fixpipeParams.subBlockId = 1;
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[(runInfo.loop % 2) * constInfo_.s2BaseSize / 2],
                cL0_[(l0BufIdx_ % L0_BUF_NUM) * l0cBufferOffset_ + (s1gSizeAlign2G / 2) * 16], fixpipeParams);
        } else {
            fixpipeParams.mSize = s1gSizeAlign2G;
            fixpipeParams.dualDstCtl = 1;
            if (nSize <= (256 / sizeof(float))) {
                fixpipeParams.nSize = nSize;
                fixpipeParams.params.ndNum = 1;
                fixpipeParams.params.srcNdStride = 0;
                fixpipeParams.params.dstNdStride = 0;
            } else {
                fixpipeParams.nSize = S2_BASIC_BLOCK_L0 / 2;
                fixpipeParams.params.ndNum = 2;
                fixpipeParams.params.srcNdStride = ((fixpipeParams.mSize + 15) / 16) * fixpipeParams.nSize;
                fixpipeParams.params.dstNdStride = constInfo_.s2BaseSize * constInfo_.mBaseSizeMax / 2;
            }
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[(runInfo.loop % 2) * constInfo_.s2BaseSize / 2],
                cL0_[(l0BufIdx_ % L0_BUF_NUM) * l0cBufferOffset_], fixpipeParams);
        }
    } else {
        uint32_t nSize = CeilAlign(s2L0RealSize, static_cast<uint64_t>(UB_BLOCK / sizeof(QK_T)));
        // 有效数据不足16行，只需输出部分行即可; L0C上bmm1结果矩阵M方向size必须是偶数
        uint32_t mSize = s1gSizeAlign2G;
        // L0C上matmul结果相邻连续数据片断间隔, 单位为16 * sizeof(T)
        uint32_t srcStride = ((mSize + 15) / 16) * 16;
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C->UB
        fixpipeParams.nSize = nSize;
        fixpipeParams.mSize = mSize / 2; // M方向每个AIV一半
        fixpipeParams.srcStride = srcStride;
        fixpipeParams.dstStride = UB_BANK_DEPTH_STRIDE / sizeof(QK_T); // 落到同一个bank
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        // F322BF16和ReLU属于随路功能，不能与dualDstCtl同时使用，分别写入两个SUB BLOCK。
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.quantPre = F322BF16;
        fixpipeParams.reluEn = true;
        fixpipeParams.subBlockId = 0;
        Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(mm1ResUB_[(runInfo.loop % 2) * (UB_BANK_STRIDE / sizeof(QK_T))],
                                                     cL0_[(l0BufIdx_ % L0_BUF_NUM) * l0cBufferOffset_], fixpipeParams);

        fixpipeParams.subBlockId = 1;
        Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(mm1ResUB_[(runInfo.loop % 2) * (UB_BANK_STRIDE / sizeof(QK_T))],
                                                     cL0_[(l0BufIdx_ % L0_BUF_NUM) * l0cBufferOffset_ + mSize / 2 * 16],
                                                     fixpipeParams);
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::AllocEventID()
{
    SetMMLayoutTransform(true);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 2);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 3);

    SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + 0);
    SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + 1);

    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);

    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::FreeEventID()
{
    SetMMLayoutTransform(false);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 2);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 3);

    WaitFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + 0);
    WaitFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT + 1);

    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);

    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
}

// =========================================================================
// ULTRA-TIGHT SHARED-K AIC LOOP (M=256, D=128, s2Block=128, PA block=128)
// - Pre-reads block_table once into stack array (zero GM reads in hot loop)
// - Hoists Q into L0A[0] once (zero L0A reloads)
// - 4-slot L1 K-prefetch (2 chunks ahead, contiguous PA merge)
// - Pre-computed constant params (zero 64-bit div/align in hot loop)
// =========================================================================
template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::RunFastCubeLoop(
    uint32_t bIdx, uint32_t s2Start, uint32_t numSteps,
    uint64_t tensorQueryOffset, uint64_t tensorQScaleOffset)
{
    const uint64_t btBase = static_cast<uint64_t>(bIdx) * constInfo_.maxBlockNumPerBatch + s2Start;

    SetMMLayoutTransform(true);

    // 1. Load Q [256, 128] GM -> L1[0] -> L0A[0] ONCE!
    {
        Nd2NzParams qNd2Nz;
        qNd2Nz.ndNum = 1;
        qNd2Nz.nValue = 256;
        qNd2Nz.dValue = qkHeadDim_;
        qNd2Nz.srcDValue = qkHeadDim_;
        qNd2Nz.dstNzC0Stride = 256;
        qNd2Nz.dstNzNStride = 1;
        qNd2Nz.srcNdMatrixStride = 0;
        qNd2Nz.dstNzMatrixStride = 0;
        DataCopy(queryL1_[0], queryGm_[tensorQueryOffset], qNd2Nz);

        if constexpr (IS_MX) {
            LocalTensor<bfloat16_t> scaleL1 = queryScaleL1_[0].template ReinterpretCast<bfloat16_t>();
            Dn2NzParams dn2Nz;
            dn2Nz.dnNum = 1;
            dn2Nz.nValue = scaleHeadDim_ / FP8_TWO;
            dn2Nz.dValue = 256;
            dn2Nz.srcDnMatrixStride = 0;
            dn2Nz.srcDValue = scaleHeadDim_ / FP8_TWO;
            dn2Nz.dstNzC0Stride = scaleHeadDim_ / FP8_TWO;
            dn2Nz.dstNzNStride = 1;
            dn2Nz.dstNzMatrixStride = 0;
            DataCopy(scaleL1, mxQueryScaleGmBf16_[tensorQScaleOffset / FP8_TWO], dn2Nz);
        }

        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

        LoadData2DParamsV2 l2dQ;
        l2dQ.mStartPosition = 0;
        l2dQ.kStartPosition = 0;
        l2dQ.mStep = 16; // 256 / 16
        l2dQ.kStep = IS_MXFP4 ? 2 : 4;
        l2dQ.srcStride = 16;
        l2dQ.dstStride = 16;
        l2dQ.ifTranspose = false;
        if constexpr (IS_MX) {
            LoadData2DMxParams l2dMx;
            l2dMx.xStartPosition = 0;
            l2dMx.yStartPosition = 0;
            l2dMx.xStep = 16;
            l2dMx.yStep = 2;
            l2dMx.srcStride = 2;
            l2dMx.dstStride = 2;
            LocalTensor<fp8_e8m0_t> qScaleL1 = queryScaleL1_[0].template ReinterpretCast<fp8_e8m0_t>();
            if constexpr (IS_MXFP4) {
                LocalTensor<MX_DATA_SRC_T> qL1Mx = queryL1_[0].template ReinterpretCast<MX_DATA_SRC_T>();
                LoadData(queryL0_[0], qL1Mx, qScaleL1, l2dQ, l2dMx);
            } else {
                LoadData(queryL0_[0], queryL1_[0], qScaleL1, l2dQ, l2dMx);
            }
        } else {
            LoadData(queryL0_[0], queryL1_[0], l2dQ);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
    }

    // 2. Precompute constant params ONCE outside loop!
    const bool use256 = (s2BasicBlock_ == 256);
    const uint32_t kBufStride = keyBufferOffset_;
    const uint32_t ksBufStride = keyScaleBufferOffset_;
    const uint32_t kScaleStride0 = constInfo_.keyDequantScaleStride0;
    const bool ksContig = (kScaleStride0 == 128U * scaleHeadDim_);

    Nd2NzParams kNd2Nz256;
    kNd2Nz256.ndNum = 1; kNd2Nz256.nValue = 256; kNd2Nz256.dValue = qkHeadDim_;
    kNd2Nz256.srcDValue = qkHeadDim_; kNd2Nz256.dstNzC0Stride = 256; kNd2Nz256.dstNzNStride = 1;
    kNd2Nz256.srcNdMatrixStride = 0; kNd2Nz256.dstNzMatrixStride = 0;

    Nd2NzParams kNd2Nz128in256 = kNd2Nz256;
    kNd2Nz128in256.nValue = 128;

    Nd2NzParams kNd2Nz128 = kNd2Nz256;
    kNd2Nz128.nValue = 128; kNd2Nz128.dstNzC0Stride = 128;

    Dn2NzParams ksDn2Nz256;
    ksDn2Nz256.dnNum = 1; ksDn2Nz256.nValue = 2; ksDn2Nz256.dValue = 256;
    ksDn2Nz256.srcDnMatrixStride = 0; ksDn2Nz256.srcDValue = 2;
    ksDn2Nz256.dstNzC0Stride = 2; ksDn2Nz256.dstNzNStride = 1; ksDn2Nz256.dstNzMatrixStride = 0;

    Dn2NzParams ksDn2Nz128 = ksDn2Nz256;
    ksDn2Nz128.dValue = 128;

    MmadParams mmadParams;
    mmadParams.m = 256; mmadParams.n = 128; mmadParams.k = 128;
    mmadParams.cmatrixInitVal = true; mmadParams.cmatrixSource = false;

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpParams;
    if constexpr (std::is_same_v<QK_T, float>) {
        fixpParams.srcStride = 256;
        fixpParams.dstStride = UB_BANK_DEPTH_STRIDE / sizeof(float);
        fixpParams.nSize = 64;
        fixpParams.params.ndNum = 2;
        fixpParams.params.srcNdStride = 16 * 64;
        fixpParams.params.dstNdStride = 128 * 128;
        if constexpr (QLIV2T::fixpipeF32Relu) {
            fixpParams.mSize = 128;
            fixpParams.dualDstCtl = 0;
            fixpParams.reluEn = true;
        } else {
            fixpParams.mSize = 256;
            fixpParams.dualDstCtl = 1;
            fixpParams.reluEn = false;
        }
    } else {
        fixpParams.nSize = 128;
        fixpParams.mSize = 128;
        fixpParams.srcStride = 256;
        fixpParams.dstStride = UB_BANK_DEPTH_STRIDE / sizeof(bfloat16_t);
        fixpParams.params.ndNum = 1;
        fixpParams.params.srcNdStride = 0;
        fixpParams.params.dstNdStride = 0;
        fixpParams.dualDstCtl = 0;
        fixpParams.quantPre = F322BF16;
        fixpParams.reluEn = true;
    }

    auto issueChunk = [&](uint32_t chunkIdx) __aicore__ {
        uint32_t kSlot = chunkIdx & 3U;
        if (use256) {
            uint32_t s0 = chunkIdx * 2U;
            uint32_t b0 = static_cast<uint32_t>(blkTableGm_.GetValue(btBase + s0));
            bool hasSecond = (s0 + 1U < numSteps);
            uint32_t b1 = hasSecond ? static_cast<uint32_t>(blkTableGm_.GetValue(btBase + s0 + 1U)) : 0U;
            if (hasSecond && keyBlocksContiguous_ && (b1 == b0 + 1U)) {
                DataCopy(keyL1_[kSlot * kBufStride], keyGm_[static_cast<uint64_t>(b0) * constInfo_.keyStride0], kNd2Nz256);
                if constexpr (IS_MX) {
                    LocalTensor<bfloat16_t> sL1 = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<bfloat16_t>();
                    if (ksContig) {
                        DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz256);
                    } else {
                        DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz128);
                        DataCopy(sL1[256], mxKeyScaleGmBf16_[(static_cast<uint64_t>(b1) * kScaleStride0) / 2U], ksDn2Nz128);
                    }
                }
            } else if (hasSecond) {
                DataCopy(keyL1_[kSlot * kBufStride], keyGm_[static_cast<uint64_t>(b0) * constInfo_.keyStride0], kNd2Nz128in256);
                DataCopy(keyL1_[kSlot * kBufStride + 128U * FP8_BLOCK_CUBE],
                         keyGm_[static_cast<uint64_t>(b1) * constInfo_.keyStride0], kNd2Nz128in256);
                if constexpr (IS_MX) {
                    LocalTensor<bfloat16_t> sL1 = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<bfloat16_t>();
                    DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz128);
                    DataCopy(sL1[256], mxKeyScaleGmBf16_[(static_cast<uint64_t>(b1) * kScaleStride0) / 2U], ksDn2Nz128);
                }
            } else {
                DataCopy(keyL1_[kSlot * kBufStride], keyGm_[static_cast<uint64_t>(b0) * constInfo_.keyStride0], kNd2Nz128);
                if constexpr (IS_MX) {
                    LocalTensor<bfloat16_t> sL1 = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<bfloat16_t>();
                    DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz128);
                }
            }
        } else {
            uint32_t b0 = static_cast<uint32_t>(blkTableGm_.GetValue(btBase + chunkIdx));
            DataCopy(keyL1_[kSlot * kBufStride], keyGm_[static_cast<uint64_t>(b0) * constInfo_.keyStride0], kNd2Nz128);
            if constexpr (IS_MX) {
                LocalTensor<bfloat16_t> sL1 = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<bfloat16_t>();
                DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz128);
            }
        }
    };

    // Hoist LoadData param structs outside the 128-step hot loop!
    LoadData2DParamsV2 l2dK;
    l2dK.kStartPosition = 0;
    l2dK.mStep = 8;
    l2dK.kStep = IS_MXFP4 ? 2 : 4;
    l2dK.dstStride = 8;
    l2dK.ifTranspose = false;
    LoadData2DMxParams l2dMx;
    l2dMx.yStartPosition = 0;
    l2dMx.xStep = 8;
    l2dMx.yStep = 2;
    l2dMx.srcStride = 2;
    l2dMx.dstStride = 2;

    // 3. Init pipeline events (use EVENT_ID2..5 to avoid colliding with internal EVENT_ID0/1!)
    for (uint32_t e = 0; e < 4; ++e) { SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + e); }
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);

    const uint32_t numChunks = use256 ? ((numSteps + 1U) >> 1) : numSteps;
    const uint32_t prefetchDepth = (numChunks >= 2U) ? 2U : numChunks;
    for (uint32_t p = 0; p < prefetchDepth; ++p) {
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + p);
        issueChunk(p);
        SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE1_MTE2_EVENT + p);
    }

    // 4. Tight hot loop!
    for (uint32_t step = 0; step < numSteps; ++step) {
        uint32_t c = use256 ? (step >> 1) : step;
        uint32_t half = use256 ? (step & 1U) : 0U;
        uint32_t kSlot = c & 3U;
        uint32_t l0Slot = step & 1U;

        if (half == 0U) {
            if (c + prefetchDepth < numChunks) {
                uint32_t nc = c + prefetchDepth;
                uint32_t nkSlot = nc & 3U;
                WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + nkSlot);
                issueChunk(nc);
                SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE1_MTE2_EVENT + nkSlot);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(KEY_MTE1_MTE2_EVENT + kSlot);
        }

        // Load K L1 -> L0B
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0Slot);
        {
            uint32_t chunkHas2 = (use256 && (c * 2U + 1U < numSteps)) ? 1U : 0U;
            l2dK.mStartPosition = (half == 0U) ? 0U : 8U;
            l2dK.srcStride = chunkHas2 ? 16 : 8;
            if constexpr (IS_MX) {
                l2dMx.xStartPosition = l2dK.mStartPosition;
                LocalTensor<L0_K_T> kL0T = keyL0_[l0Slot * KEY_L0_BUFFER_OFFSET];
                LocalTensor<fp8_e8m0_t> ksL1T = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<fp8_e8m0_t>();
                if constexpr (IS_MXFP4) {
                    LocalTensor<MX_DATA_SRC_T> kL1Mx = keyL1_[kSlot * kBufStride].template ReinterpretCast<MX_DATA_SRC_T>();
                    LoadData(kL0T, kL1Mx, ksL1T, l2dK, l2dMx);
                } else {
                    LoadData(kL0T, keyL1_[kSlot * kBufStride], ksL1T, l2dK, l2dMx);
                }
            } else {
                LoadData(keyL0_[l0Slot * KEY_L0_BUFFER_OFFSET], keyL1_[kSlot * kBufStride], l2dK);
            }
        }
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0Slot);
        if (!use256 || half == 1U || step == numSteps - 1U) {
            SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + kSlot);
        }

        // Mmad
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0Slot);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0Slot);
        Mmad(cL0_[l0Slot * l0cBufferOffset_], queryL0_[0], keyL0_[l0Slot * KEY_L0_BUFFER_OFFSET], mmadParams);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0Slot);
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT + l0Slot);

        // Fixpipe L0C -> UB
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT + l0Slot);
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_VC_EVENT + l0Slot);
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_VC_EVENT + l0Slot + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);

        if constexpr (std::is_same_v<QK_T, float>) {
            if constexpr (QLIV2T::fixpipeF32Relu) {
                fixpParams.subBlockId = 0;
                Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                    mm1ResUB_[l0Slot * 64U], cL0_[l0Slot * l0cBufferOffset_], fixpParams);
                fixpParams.subBlockId = 1;
                Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                    mm1ResUB_[l0Slot * 64U], cL0_[l0Slot * l0cBufferOffset_ + 128U * 16U], fixpParams);
            } else {
                Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                    mm1ResUB_[l0Slot * 64U], cL0_[l0Slot * l0cBufferOffset_], fixpParams);
            }
        } else {
            fixpParams.subBlockId = 0;
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[l0Slot * 128U], cL0_[l0Slot * l0cBufferOffset_], fixpParams);
            fixpParams.subBlockId = 1;
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[l0Slot * 128U], cL0_[l0Slot * l0cBufferOffset_ + 128U * 16U], fixpParams);
        }

        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0Slot);
        CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_CV_EVENT + l0Slot);
        CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_CV_EVENT + l0Slot + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    }

    // 5. Drain all events cleanly
    for (uint32_t e = 0; e < 4; ++e) { WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + e); }
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT + 0);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT + 1);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
        QLIV2Common::ConstInfo::CROSS_VC_EVENT + 0 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
        QLIV2Common::ConstInfo::CROSS_VC_EVENT + 1 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    SetMMLayoutTransform(false);
}

// =========================================================================
// ULTRA-TIGHT T=4 (M=128, N=256, 64 chunks) AIC LOOP!
// - 2x fewer Mmad/Fixpipe/CrossCore handshakes (64 vs 128)!
// - Single 256-row LoadData L1->L0B, Mmad(128, 256, 128), Fixpipe ndNum=4 (FP32) / ndNum=2 (BF16)!
// =========================================================================
template <typename QLIV2T>
__aicore__ inline void QLIV2Matmul<QLIV2T>::RunFastCubeLoopT4N256(
    uint32_t bIdx, uint32_t s2Start, uint32_t numSteps,
    uint64_t tensorQueryOffset, uint64_t tensorQScaleOffset)
{
    const uint64_t btBase = static_cast<uint64_t>(bIdx) * constInfo_.maxBlockNumPerBatch + s2Start;
    const uint32_t numChunks = numSteps >> 1; // guaranteed even & >= 1

    SetMMLayoutTransform(true);

    // 1. Load Q [128, 128] GM -> L1[0] -> L0A[0] ONCE!
    {
        Nd2NzParams qNd2Nz;
        qNd2Nz.ndNum = 1;
        qNd2Nz.nValue = 128;
        qNd2Nz.dValue = qkHeadDim_;
        qNd2Nz.srcDValue = qkHeadDim_;
        qNd2Nz.dstNzC0Stride = 128;
        qNd2Nz.dstNzNStride = 1;
        qNd2Nz.srcNdMatrixStride = 0;
        qNd2Nz.dstNzMatrixStride = 0;
        DataCopy(queryL1_[0], queryGm_[tensorQueryOffset], qNd2Nz);

        if constexpr (IS_MX) {
            LocalTensor<bfloat16_t> scaleL1 = queryScaleL1_[0].template ReinterpretCast<bfloat16_t>();
            Dn2NzParams dn2Nz;
            dn2Nz.dnNum = 1;
            dn2Nz.nValue = scaleHeadDim_ / FP8_TWO;
            dn2Nz.dValue = 128;
            dn2Nz.srcDnMatrixStride = 0;
            dn2Nz.srcDValue = scaleHeadDim_ / FP8_TWO;
            dn2Nz.dstNzC0Stride = scaleHeadDim_ / FP8_TWO;
            dn2Nz.dstNzNStride = 1;
            dn2Nz.dstNzMatrixStride = 0;
            DataCopy(scaleL1, mxQueryScaleGmBf16_[tensorQScaleOffset / FP8_TWO], dn2Nz);
        }

        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

        LoadData2DParamsV2 l2dQ;
        l2dQ.mStartPosition = 0;
        l2dQ.kStartPosition = 0;
        l2dQ.mStep = 8; // 128 / 16
        l2dQ.kStep = IS_MXFP4 ? 2 : 4;
        l2dQ.srcStride = 8;
        l2dQ.dstStride = 8;
        l2dQ.ifTranspose = false;
        if constexpr (IS_MX) {
            LoadData2DMxParams l2dMx;
            l2dMx.xStartPosition = 0;
            l2dMx.yStartPosition = 0;
            l2dMx.xStep = 8;
            l2dMx.yStep = 2;
            l2dMx.srcStride = 2;
            l2dMx.dstStride = 2;
            LocalTensor<fp8_e8m0_t> qScaleL1 = queryScaleL1_[0].template ReinterpretCast<fp8_e8m0_t>();
            if constexpr (IS_MXFP4) {
                LocalTensor<MX_DATA_SRC_T> qL1Mx = queryL1_[0].template ReinterpretCast<MX_DATA_SRC_T>();
                LoadData(queryL0_[0], qL1Mx, qScaleL1, l2dQ, l2dMx);
            } else {
                LoadData(queryL0_[0], queryL1_[0], qScaleL1, l2dQ, l2dMx);
            }
        } else {
            LoadData(queryL0_[0], queryL1_[0], l2dQ);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4);
    }

    // 2. Precompute constant params ONCE outside loop!
    const uint32_t kBufStride = keyBufferOffset_;
    const uint32_t ksBufStride = keyScaleBufferOffset_;
    const uint32_t kScaleStride0 = constInfo_.keyDequantScaleStride0;
    const bool ksContig = (kScaleStride0 == 128U * scaleHeadDim_);
    constexpr uint64_t KEY_L0_N256_OFFSET = 256ULL * D_BASIC_BLOCK_L0;
    constexpr uint64_t L0C_N256_OFFSET = 128ULL * 256ULL;

    Nd2NzParams kNd2Nz256;
    kNd2Nz256.ndNum = 1; kNd2Nz256.nValue = 256; kNd2Nz256.dValue = qkHeadDim_;
    kNd2Nz256.srcDValue = qkHeadDim_; kNd2Nz256.dstNzC0Stride = 256; kNd2Nz256.dstNzNStride = 1;
    kNd2Nz256.srcNdMatrixStride = 0; kNd2Nz256.dstNzMatrixStride = 0;

    Nd2NzParams kNd2Nz128in256 = kNd2Nz256;
    kNd2Nz128in256.nValue = 128;

    Dn2NzParams ksDn2Nz256;
    ksDn2Nz256.dnNum = 1; ksDn2Nz256.nValue = 2; ksDn2Nz256.dValue = 256;
    ksDn2Nz256.srcDnMatrixStride = 0; ksDn2Nz256.srcDValue = 2;
    ksDn2Nz256.dstNzC0Stride = 2; ksDn2Nz256.dstNzNStride = 1; ksDn2Nz256.dstNzMatrixStride = 0;

    Dn2NzParams ksDn2Nz128 = ksDn2Nz256;
    ksDn2Nz128.dValue = 128;

    LoadData2DParamsV2 l2dK;
    l2dK.mStartPosition = 0; l2dK.kStartPosition = 0;
    l2dK.mStep = 16; // 256 / 16
    l2dK.kStep = IS_MXFP4 ? 2 : 4;
    l2dK.srcStride = 16; l2dK.dstStride = 16;
    l2dK.ifTranspose = false;

    LoadData2DMxParams l2dMx;
    l2dMx.xStartPosition = 0; l2dMx.yStartPosition = 0;
    l2dMx.xStep = 16; l2dMx.yStep = 2;
    l2dMx.srcStride = 2; l2dMx.dstStride = 2;

    MmadParams mmadParams;
    mmadParams.m = 128; mmadParams.n = 256; mmadParams.k = 128;
    mmadParams.cmatrixInitVal = true; mmadParams.cmatrixSource = false;

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpParams;
    if constexpr (std::is_same_v<QK_T, float>) {
        fixpParams.srcStride = 128;
        fixpParams.dstStride = UB_BANK_DEPTH_STRIDE / sizeof(float); // 128 floats
        fixpParams.mSize = 128;
        fixpParams.nSize = 64;
        fixpParams.dualDstCtl = 1;
        fixpParams.reluEn = false;
        fixpParams.params.ndNum = 4;
        fixpParams.params.srcNdStride = 8 * 64;    // 512
        fixpParams.params.dstNdStride = 64 * 128;  // 8192 floats per 64-col slice
    } else {
        fixpParams.srcStride = 128;
        fixpParams.dstStride = UB_BANK_DEPTH_STRIDE / sizeof(bfloat16_t); // 256 bf16
        fixpParams.mSize = 64;
        fixpParams.nSize = 128;
        fixpParams.dualDstCtl = 0;
        fixpParams.quantPre = F322BF16;
        fixpParams.reluEn = true;
        fixpParams.params.ndNum = 2;
        fixpParams.params.srcNdStride = 8 * 128;   // 1024
        fixpParams.params.dstNdStride = 64 * 256;  // 16384 bf16 per 128-col slice
    }

    auto issueChunk = [&](uint32_t chunkIdx) __aicore__ {
        uint32_t kSlot = chunkIdx & 3U;
        uint32_t s0 = chunkIdx * 2U;
        uint32_t b0 = static_cast<uint32_t>(blkTableGm_.GetValue(btBase + s0));
        uint32_t b1 = static_cast<uint32_t>(blkTableGm_.GetValue(btBase + s0 + 1U));
        if (keyBlocksContiguous_ && (b1 == b0 + 1U)) {
            DataCopy(keyL1_[kSlot * kBufStride], keyGm_[static_cast<uint64_t>(b0) * constInfo_.keyStride0], kNd2Nz256);
            if constexpr (IS_MX) {
                LocalTensor<bfloat16_t> sL1 = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<bfloat16_t>();
                if (ksContig) {
                    DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz256);
                } else {
                    DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz128);
                    DataCopy(sL1[256], mxKeyScaleGmBf16_[(static_cast<uint64_t>(b1) * kScaleStride0) / 2U], ksDn2Nz128);
                }
            }
        } else {
            DataCopy(keyL1_[kSlot * kBufStride], keyGm_[static_cast<uint64_t>(b0) * constInfo_.keyStride0], kNd2Nz128in256);
            DataCopy(keyL1_[kSlot * kBufStride + 128U * FP8_BLOCK_CUBE],
                     keyGm_[static_cast<uint64_t>(b1) * constInfo_.keyStride0], kNd2Nz128in256);
            if constexpr (IS_MX) {
                LocalTensor<bfloat16_t> sL1 = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<bfloat16_t>();
                DataCopy(sL1, mxKeyScaleGmBf16_[(static_cast<uint64_t>(b0) * kScaleStride0) / 2U], ksDn2Nz128);
                DataCopy(sL1[256], mxKeyScaleGmBf16_[(static_cast<uint64_t>(b1) * kScaleStride0) / 2U], ksDn2Nz128);
            }
        }
    };

    // 3. Init pipeline events (EVENT_ID2..5)
    for (uint32_t e = 0; e < 4; ++e) { SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + e); }
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);

    const uint32_t prefetchDepth = (numChunks >= 2U) ? 2U : numChunks;
    for (uint32_t p = 0; p < prefetchDepth; ++p) {
        WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + p);
        issueChunk(p);
        SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE1_MTE2_EVENT + p);
    }

    // 4. 64-chunk hot loop!
    for (uint32_t c = 0; c < numChunks; ++c) {
        uint32_t kSlot = c & 3U;
        uint32_t l0Slot = c & 1U;

        if (c + prefetchDepth < numChunks) {
            uint32_t nc = c + prefetchDepth;
            uint32_t nkSlot = nc & 3U;
            WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + nkSlot);
            issueChunk(nc);
            SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE1_MTE2_EVENT + nkSlot);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(KEY_MTE1_MTE2_EVENT + kSlot);

        // Single 256-row LoadData L1 -> L0B
        WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0Slot);
        if constexpr (IS_MX) {
            LocalTensor<L0_K_T> kL0T = keyL0_[l0Slot * KEY_L0_N256_OFFSET];
            LocalTensor<fp8_e8m0_t> ksL1T = keyScaleL1_[kSlot * ksBufStride].template ReinterpretCast<fp8_e8m0_t>();
            if constexpr (IS_MXFP4) {
                LocalTensor<MX_DATA_SRC_T> kL1Mx = keyL1_[kSlot * kBufStride].template ReinterpretCast<MX_DATA_SRC_T>();
                LoadData(kL0T, kL1Mx, ksL1T, l2dK, l2dMx);
            } else {
                LoadData(kL0T, keyL1_[kSlot * kBufStride], ksL1T, l2dK, l2dMx);
            }
        } else {
            LoadData(keyL0_[l0Slot * KEY_L0_N256_OFFSET], keyL1_[kSlot * kBufStride], l2dK);
        }
        SetFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0Slot);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + kSlot);

        // Mmad (128 x 256 x 128)
        WaitFlag<HardEvent::MTE1_M>(MTE1_M_EVENT + l0Slot);
        WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0Slot);
        Mmad(cL0_[l0Slot * L0C_N256_OFFSET], queryL0_[0], keyL0_[l0Slot * KEY_L0_N256_OFFSET], mmadParams);
        SetFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + l0Slot);
        SetFlag<HardEvent::M_FIX>(M_FIX_EVENT + l0Slot);

        // Fixpipe L0C -> UB
        WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT + l0Slot);
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_VC_EVENT + l0Slot);
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_VC_EVENT + l0Slot + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);

        if constexpr (std::is_same_v<QK_T, float>) {
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[l0Slot * 64U], cL0_[l0Slot * L0C_N256_OFFSET], fixpParams);
        } else {
            fixpParams.subBlockId = 0;
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[l0Slot * 128U], cL0_[l0Slot * L0C_N256_OFFSET], fixpParams);
            fixpParams.subBlockId = 1;
            Fixpipe<QK_T, CL0_T, QLIV2_CFG_ROW_MAJOR_UB>(
                mm1ResUB_[l0Slot * 128U], cL0_[l0Slot * L0C_N256_OFFSET + 64U * 16U], fixpParams);
        }

        SetFlag<HardEvent::FIX_M>(FIX_M_EVENT + l0Slot);
        CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_CV_EVENT + l0Slot);
        CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_CV_EVENT + l0Slot + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    }

    // 5. Drain all events cleanly
    for (uint32_t e = 0; e < 4; ++e) { WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + e); }
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 0);
    WaitFlag<HardEvent::M_MTE1>(M_MTE1_EVENT + 1);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 0);
    WaitFlag<HardEvent::FIX_M>(FIX_M_EVENT + 1);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT + 0);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT + 1);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
        QLIV2Common::ConstInfo::CROSS_VC_EVENT + 0 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
        QLIV2Common::ConstInfo::CROSS_VC_EVENT + 1 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
    SetMMLayoutTransform(false);
}
} // namespace QLIV2Kernel
#endif // QUANT_LIGHTNING_INDEXER_V2_SERVICE_CUBE_H
