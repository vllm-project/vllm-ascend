// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "types.h"

namespace vllm_ascend {
template<class T> __aicore__ inline void LoraCopyIn(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src, uint32_t count) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    // 310P has no DataCopyPad. Read whole blocks by DMA and only the
    // remaining elements by scalar, without reading past the last row.
    constexpr uint32_t block = 32 / sizeof(T);
    const uint32_t bulk = count / block * block;
    if (bulk != 0) {
        AscendC::DataCopy(dst, src, bulk);
    }
    if (bulk != count) {
        SetWaitFlag<AscendC::HardEvent::MTE2_S>();
        for (uint32_t i = bulk; i < count; ++i) {
            dst.SetValue(i, src.GetValue(i));
        }
        SetWaitFlag<AscendC::HardEvent::S_V>();
    }
#else
    if ((count*sizeof(T))%32 == 0 && reinterpret_cast<uint64_t>(src.GetPhyAddr())%32 == 0) {
        AscendC::DataCopy(dst, src, count);
    } else {
        AscendC::DataCopyParams cp{1, static_cast<uint16_t>(count*sizeof(T)), 0, 0};
        AscendC::DataCopyPadParams pad{false,0,0,0};
        AscendC::DataCopyPad(dst,src,cp,pad);
    }
#endif
}
template<class T> __aicore__ inline void LoraCopyOut(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<T> src, uint32_t count) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    // The binding stages partial output rows in a block-padded tensor.
    constexpr uint32_t block = 32 / sizeof(T);
    AscendC::DataCopy(dst, src, (count + block - 1) / block * block);
#else
    if ((count*sizeof(T))%32 == 0 && reinterpret_cast<uint64_t>(dst.GetPhyAddr())%32 == 0) {
        AscendC::DataCopy(dst, src, count);
    } else {
        AscendC::DataCopyParams cp{1, static_cast<uint16_t>(count*sizeof(T)), 0, 0};
        AscendC::DataCopyPad(dst,src,cp);
    }
#endif
}
}
