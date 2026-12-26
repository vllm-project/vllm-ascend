/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Adapted from cann/ops-transformer 71110ce11, vf_mul_sel_softmaxflashv2_cast_nz_sfa.h.
#ifndef SMLA_VLLM_A5_VECTOR_UTILS_H
#define SMLA_VLLM_A5_VECTOR_UTILS_H

#include "kernel_operator.h"

namespace FaVectorApi {
template <typename T>
__simd_vf__ inline void InitSoftmaxFromSinksVF(__ubuf__ T* sumUb, __ubuf__ T* maxUb, __ubuf__ T* sinksUb,
                                               uint32_t sinksOffset, const T R0, uint32_t m)
{
    AscendC::Reg::RegTensor<T> vreg_sinks;
    AscendC::Reg::RegTensor<T> vreg_sum;
    AscendC::Reg::MaskReg preg_m = AscendC::Reg::UpdateMask<T>(m);
    AscendC::Reg::UnalignRegForLoad ureg;
    auto srcUbT = sinksUb + sinksOffset;
    AscendC::Reg::LoadUnAlignPre(ureg, srcUbT);
    AscendC::Reg::LoadUnAlign(vreg_sinks, ureg, srcUbT);
    AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM_B32>(maxUb, vreg_sinks, preg_m);
    AscendC::Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, T>(vreg_sum, R0, preg_m);
    AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM_B32>(sumUb, vreg_sum, preg_m);
}

template <typename T>
__aicore__ inline void InitSoftmaxFromSinks(const LocalTensor<T>& sumTensor, const LocalTensor<T>& maxTensor,
                                            const LocalTensor<T>& sinksTensor, uint32_t sinksOffset, const T R0,
                                            uint32_t m)
{
    __ubuf__ T* sumUb = (__ubuf__ T*)sumTensor.GetPhyAddr();
    __ubuf__ T* maxUb = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ T* sinksUb = (__ubuf__ T*)sinksTensor.GetPhyAddr();
    InitSoftmaxFromSinksVF<T>(sumUb, maxUb, sinksUb, sinksOffset, R0, m);
}

template <typename T>
__simd_vf__ inline void ComputeLseVF(__ubuf__ T* outLseUb, __ubuf__ T* sumUb, __ubuf__ T* maxUb, uint32_t m)
{
    AscendC::Reg::RegTensor<T> vreg_outLse;
    AscendC::Reg::RegTensor<T> vreg_sum;
    AscendC::Reg::RegTensor<T> vreg_max;
    AscendC::Reg::RegTensor<T> vreg_tmp;
    AscendC::Reg::MaskReg preg_m = AscendC::Reg::UpdateMask<T>(m);
    AscendC::Reg::LoadAlign(vreg_sum, sumUb);
    AscendC::Reg::LoadAlign(vreg_max, maxUb);
    AscendC::Reg::Log<T, AscendC::Reg::MaskMergeMode::ZEROING>(vreg_tmp, vreg_sum, preg_m);
    AscendC::Reg::Add(vreg_outLse, vreg_tmp, vreg_max, preg_m);
    AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(outLseUb, vreg_outLse, preg_m);
}

template <typename T>
__aicore__ inline void ComputeLse(const LocalTensor<T>& outLseTensor, const LocalTensor<T>& sumTensor,
                                  const LocalTensor<T>& maxTensor, uint32_t m)
{
    __ubuf__ T* outLseUb = (__ubuf__ T*)outLseTensor.GetPhyAddr();
    __ubuf__ T* sumUb = (__ubuf__ T*)sumTensor.GetPhyAddr();
    __ubuf__ T* maxUb = (__ubuf__ T*)maxTensor.GetPhyAddr();
    ComputeLseVF<T>(outLseUb, sumUb, maxUb, m);
}
} // namespace FaVectorApi
#endif
