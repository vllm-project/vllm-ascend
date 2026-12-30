/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file c8_service_cube_mla.h
 */
#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_C8_SERVICE_CUBE_MLA_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_C8_SERVICE_CUBE_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "c8_common_arch35.h"

// The installed AscendC package flattens each dependency's op_kernel directory.
#if __has_include("../common/offset_calculator.h")
#include "../common/offset_calculator.h"
#elif __has_include("../common/op_kernel/offset_calculator.h")
#include "../common/op_kernel/offset_calculator.h"
#elif __has_include("../../common/op_kernel/offset_calculator.h")
#include "../../common/op_kernel/offset_calculator.h"
#else
#include "../../../../common/op_kernel/offset_calculator.h"
#endif

#if __has_include("../common/matmul.h")
#include "../common/matmul.h"
#elif __has_include("../common/op_kernel/matmul.h")
#include "../common/op_kernel/matmul.h"
#elif __has_include("../../common/op_kernel/matmul.h")
#include "../../common/op_kernel/matmul.h"
#else
#include "../../../../common/op_kernel/matmul.h"
#endif
#if __has_include("../common/CopyInL1.h")
#include "../common/CopyInL1.h"
#elif __has_include("../common/op_kernel/CopyInL1.h")
#include "../common/op_kernel/CopyInL1.h"
#elif __has_include("../../common/op_kernel/CopyInL1.h")
#include "../../common/op_kernel/CopyInL1.h"
#else
#include "../../../../common/op_kernel/CopyInL1.h"
#endif
#if __has_include("../common/FixpipeOut.h")
#include "../common/FixpipeOut.h"
#elif __has_include("../common/op_kernel/FixpipeOut.h")
#include "../common/op_kernel/FixpipeOut.h"
#elif __has_include("../../common/op_kernel/FixpipeOut.h")
#include "../../common/op_kernel/FixpipeOut.h"
#else
#include "../../../../common/op_kernel/FixpipeOut.h"
#endif

using namespace AscendC;
using namespace AscendC::Impl::Detail;

using namespace fa_base_matmul;
using namespace regbaseutil;

namespace BaseApi {
template <typename Q_T, typename T>
class QSFAMatmulService {
public:
    /* =================编译期常量的基本块信息================= */
    static constexpr uint32_t s1BaseSize = 64;
    static constexpr uint32_t s2BaseSize = 128;
    static constexpr uint32_t dBaseMatmulSize = 128;

    __aicore__ inline QSFAMatmulService() {};
    __aicore__ inline void InitCubeBlock(TPipe *pipe, BufferManager<BufferType::L1> *qsfaL1BufferManagerPtr,
        __gm__ uint8_t *query, uint32_t headDim);
    __aicore__ inline void InitCubeInput(__gm__ uint8_t *cuSeqlensQ, const ConstInfo& constInfo);
    __aicore__ inline void IterateBmm1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &output,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo);

    __aicore__ inline void IterateBmm2(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo);

private:
    __aicore__ inline void InitLocalBuffer(uint32_t headDim);
    __aicore__ inline void PrepareLeftMatrixBmm1QSFA(Buffer<BufferType::L1> &inputLeftBuf,
        RunInfo &runInfo, ConstInfo &constInfo);

    TPipe *tPipe;
    /* =====================GM变量==================== */
    FaGmTensor<Q_T, GmFormat::TNGD, int32_t> queryGm;
    /* =====================LocalBuffer变量==================== */
    // Keep all 576 Q columns in L1 across the KV tiles of a query row.
    BuffersPolicySingleBuffer<BufferType::L1> l1QBuffers;
    // L0空间buffer manager
    BufferManager<BufferType::L1> *qsfaL1BufferManagerPtr;
    BufferManager<BufferType::L0A> l0aBufferManager;
    BufferManager<BufferType::L0B> l0bBufferManager;
    BufferManager<BufferType::L0C> l0cBufferManager;
    // L0A
    BuffersPolicyDB<BufferType::L0A> mmL0ABuffers;
    // L0B
    BuffersPolicyDB<BufferType::L0B> mmL0BBuffers;
    // L0C
    BuffersPolicyDB<BufferType::L0C> mmL0CBuffers;
};

template <typename Q_T, typename T> __aicore__ inline void QSFAMatmulService<Q_T, T>::InitCubeBlock(
    TPipe *pipe, BufferManager<BufferType::L1> *qsfaL1BuffMgr, __gm__ uint8_t *query, uint32_t headDim)
{
    if ASCEND_IS_AIC {
        tPipe = pipe;
        qsfaL1BufferManagerPtr = qsfaL1BuffMgr;
        this->queryGm.gmTensor.SetGlobalBuffer((__gm__ Q_T *)query);
        InitLocalBuffer(headDim);
    }
}

template <typename Q_T, typename T>
__aicore__ inline void
QSFAMatmulService<Q_T, T>::InitCubeInput(__gm__ uint8_t *qsfaActualSeqLengthsQ, const ConstInfo& constInfo)
{
    if ASCEND_IS_AIC {
        GlobalTensor<int32_t> actualSeqQLen;
        actualSeqQLen.SetGlobalBuffer((__gm__ int32_t *)qsfaActualSeqLengthsQ);
        this->queryGm.offsetCalculator.Init(constInfo.n2Size, constInfo.gSize, C8_QUERY_DIM,
            actualSeqQLen, 1);
    }
}

template <typename Q_T, typename T>
__aicore__ inline void
QSFAMatmulService<Q_T, T>::InitLocalBuffer(uint32_t headDim)
{
    uint32_t mm1LeftSize = s1BaseSize * headDim * sizeof(Q_T);
    l1QBuffers.Init((*qsfaL1BufferManagerPtr), mm1LeftSize);

    // L0A B C 当前写死，能否通过基础api获取
    l0aBufferManager.Init(tPipe, L0AB_SHARED_SIZE_64K);
    l0bBufferManager.Init(tPipe, L0AB_SHARED_SIZE_64K);
    l0cBufferManager.Init(tPipe, L0C_SHARED_SIZE_256K);

    mmL0ABuffers.Init(l0aBufferManager, BUFFER_SIZE_16K); // db类型，填入数值是总大小的一半
    mmL0BBuffers.Init(l0bBufferManager, BUFFER_SIZE_32K);
    mmL0CBuffers.Init(l0cBufferManager, BUFFER_SIZE_128K);
}

template <typename Q_T, typename T> __aicore__ inline void QSFAMatmulService<Q_T, T>::IterateBmm1(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
    RunInfo &runInfo, ConstInfo &constInfo)
{
    Buffer<BufferType::L1> inputLeftBuf;
    PrepareLeftMatrixBmm1QSFA(inputLeftBuf, runInfo, constInfo);

    // 加载当前轮的右矩阵到L1
    inputRightBuf.WaitCrossCore(); // 核间同步，这里需要根据V0操作处理同步，确保取tensor时，数据已经准备好

    inputLeftBuf.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A
    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用

    MMParam param = {static_cast<uint32_t>(runInfo.mRealSize),  // singleM
                     static_cast<uint32_t>(runInfo.s2RealSize), // singleN
                     static_cast<uint32_t>(C8_QUERY_DIM), // singleK
                     0,    // isLeftTranspose
                     1     // isRightTranspose
                    };

    MatmulK<Q_T, Q_T, T, s1BaseSize, s2BaseSize, dBaseMatmulSize, ABLayout::MK, ABLayout::KN>(  // m,n不切，k切128
        inputLeftBuf.GetTensor<Q_T>(), inputRightBuf.GetTensor<Q_T>(), // mm1B直接用tensor的数据
        mmL0ABuffers, mmL0BBuffers, mm1ResL0C.GetTensor<T>(), param);

    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        inputLeftBuf.Set<HardEvent::MTE1_MTE2>(); // 释放L1A
    }

    mm1ResL0C.Set<HardEvent::M_FIX>();    // 通知
    mm1ResL0C.Wait<HardEvent::M_FIX>();   // 等待L0C

    outputBuf.WaitCrossCore();
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB
    fixpipeParams.mSize = Align2Func(runInfo.mRealSize); // 有效数据不足16行，只需要输出部分行即可;
    fixpipeParams.nSize = Align8Func(runInfo.s2RealSize); // L0C上的bmm1结果矩阵N方向的size大小; 同mmadParams.n; 为什么要8个元素对齐(32B对齐) // 128
    fixpipeParams.srcStride = Align16Func(fixpipeParams.mSize); // L0C上bmm1结果相邻连续数据片段间隔(前面一个数据块的头与后面数据块的头的间隔), 单位为16*sizeof(T) // 源Nz矩阵中相邻大Z排布的起始地址偏移
    fixpipeParams.dstStride = s2BaseSize; // mmResUb上两行之间的间隔，单位：element。 // 128:根据比对dump文件得到, ND方案(S1*S2)时脏数据用mask剔除
    fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分，M / 2 * N写入每个UB, M必须为2的倍数
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    fixpipeParams.params.ndNum = 1;

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放L0C
    outputBuf.SetCrossCore();
}

template <typename Q_T, typename T> __aicore__ inline void QSFAMatmulService<Q_T, T>::PrepareLeftMatrixBmm1QSFA(
    Buffer<BufferType::L1> &inputLeftBuf,
    RunInfo &runInfo, ConstInfo &constInfo)
{
    // 左矩阵复用，S2的第一次循环加载左矩阵
    // 加载左矩阵到L1, 全载
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本块：搬运Q
        inputLeftBuf = l1QBuffers.Get();
        inputLeftBuf.Wait<HardEvent::MTE1_MTE2>(); // 占用L1A
        LocalTensor<Q_T> inputLeftTensor = inputLeftBuf.GetTensor<Q_T>();
        const uint64_t gmOffset = queryGm.offsetCalculator.GetOffset(0, 0, 0, runInfo.s1oIdx, 0);
        constexpr uint32_t inputDim = C8_QUERY_DIM;
        CopyToL1Nd2Nz<Q_T>(inputLeftTensor, this->queryGm.gmTensor[gmOffset], runInfo.mRealSize, inputDim,
            constInfo.mm1Ka);

        inputLeftBuf.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非S2的第一次循环直接复用Q
        inputLeftBuf = l1QBuffers.GetPre();
        // 左矩阵复用时，sinner循环内不需要MTE2同步等待
        inputLeftBuf.Set<HardEvent::MTE2_MTE1>(); // 通知
    }
}

template <typename Q_T, typename T> __aicore__ inline void QSFAMatmulService<Q_T, T>::IterateBmm2(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
    RunInfo &runInfo, ConstInfo &constInfo)
{
    inputRightBuf.WaitCrossCore();
    Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
    mm2ResL0C.Wait<HardEvent::FIX_M>(); // 占用

    MMParam qsfaParam = {static_cast<uint32_t>(runInfo.mRealSize),   // singleM 64
                         static_cast<uint32_t>(constInfo.dSizeNope), // singleN 576->512
                         static_cast<uint32_t>(runInfo.s2RealSize),  // singleK 128
                         0, 0};

    MatmulN<Q_T, Q_T, T, s1BaseSize, s2BaseSize, dBaseMatmulSize, ABLayout::MK, ABLayout::KN>(
        inputRightBuf.GetTensor<Q_T>(s2BaseSize * constInfo.dSizeNope), // 左矩阵P 来自rope位置
        inputRightBuf.GetTensor<Q_T>(), // 右矩阵V nope
        mmL0ABuffers, mmL0BBuffers,
        mm2ResL0C.GetTensor<T>(), qsfaParam);

    inputRightBuf.SetCrossCore();   // bmm2才释放KV，在这里释放
    mm2ResL0C.Set<HardEvent::M_FIX>();  // 通知
    mm2ResL0C.Wait<HardEvent::M_FIX>(); // 等待

    outputBuf.WaitCrossCore(); //占用

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;      // L0C→UB;FixpipeParamsM300:L0C→UB
    fixpipeParams.mSize = Align2Func(runInfo.mRealSize);        // 有效数据不足16行，只需要输出部分行即可;
    fixpipeParams.nSize = Align8Func(constInfo.dSizeNope);      // L0C上的bmm1结果矩阵N方向的size大小, 分档计算且vector2中通过mask筛选出实际有效值
    fixpipeParams.srcStride = Align16Func(fixpipeParams.mSize); // L0C上bmm1结果相邻连续数据片段间隔（前面一个数据块的头与后面数据块的头的间隔）
    fixpipeParams.dstStride = Align16Func(constInfo.dSizeNope);
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    fixpipeParams.params.ndNum = 1;

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm2ResL0C.Set<HardEvent::FIX_M>(); // 释放

    outputBuf.SetCrossCore();
}

class QSFAMatmulServiceDummy {
public:
    __aicore__ inline QSFAMatmulServiceDummy() {};
    __aicore__ inline void InitCubeBlock(TPipe *pipe, BufferManager<BufferType::L1> *qsfaL1BufferManagerPtr,
        __gm__ uint8_t *query, uint32_t headDim) {}
    __aicore__ inline void InitCubeInput(__gm__ uint8_t *cuSeqlensQ, const ConstInfo& constInfo) {}
    __aicore__ inline void IterateBmm1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}

    __aicore__ inline void IterateBmm2(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}
};

}
#endif // FUSED_SPARSE_ATTENTION_OVERLAP_C8_SERVICE_CUBE_MLA_H
