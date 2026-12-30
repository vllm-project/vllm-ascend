// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "kernels.h"

namespace sfa_dcp {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void SyncPipe(event_t id = EVENT_ID0)
{
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

// Move exactly count elements, including partial DMA blocks at tile boundaries.
template <typename T>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count)
{
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(dst, src, copy, pad);
}

template <typename T>
__aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count)
{
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, copy);
}

__aicore__ inline uint64_t CompactMask(LocalTensor<uint32_t> dst, LocalTensor<uint32_t> src,
                                       LocalTensor<uint32_t> mask, uint32_t size)
{
    GatherMaskParams params;
    params.repeatTimes = 1;
    params.src0BlockStride = 1;
    params.src0RepeatStride = 8;
    params.src1RepeatStride = 8;
    uint64_t kept = 0;
    GatherMask(dst, src, mask, true, size, params, kept);
    PipeBarrier<PIPE_V>();
    return kept;
}
}  // namespace sfa_dcp
