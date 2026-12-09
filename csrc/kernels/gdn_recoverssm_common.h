// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include "kernel_operator.h"

namespace gdn_recoverssm {

constexpr int32_t kHeadDim = 128;
constexpr int32_t kWindow = 4;
constexpr int32_t kRecordGmPitch = 257;
constexpr int32_t kRecordUbPitch = 264;
constexpr float kInvSqrt128 = 0.08838834764831845f;

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> AllocUb(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(count, off);
    off = (off + count * static_cast<uint32_t>(sizeof(T)) + 31u) & ~31u;
    return t;
}

__aicore__ inline AscendC::LoadData2DParams MakeLoad2D(uint8_t repeat_times, uint16_t src_stride = 1)
{
    AscendC::LoadData2DParams p;
    p.startIndex = 0;
    p.repeatTimes = repeat_times;
    p.srcStride = src_stride;
    p.sid = 0;
    p.dstGap = 0;
    p.ifTranspose = false;
    return p;
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

}  // namespace gdn_recoverssm
