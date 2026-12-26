// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace staging_scatter_c8 {
using namespace AscendC;
constexpr uint32_t kTokenBytes = 656;
constexpr uint32_t kRawStride = 672;
using CopyQueue = TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1>;

__aicore__ inline void CopyRow(CopyQueue& queue, GlobalTensor<uint8_t>& packed,
    GlobalTensor<uint8_t>& staging, uint64_t destination, uint64_t ordinal)
{
    auto raw = queue.AllocTensor<uint8_t>();
    const DataCopyExtParams copy{1, kTokenBytes, 0, 0, 0};
    const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad<uint8_t, PaddingMode::Normal>(raw, staging[ordinal * kTokenBytes], copy, pad);
    queue.EnQue<uint8_t>(raw);
    raw = queue.DeQue<uint8_t>();
    DataCopyPad<uint8_t, PaddingMode::Normal>(packed[destination * kTokenBytes], raw, copy);
    queue.FreeTensor(raw);
}
}  // namespace staging_scatter_c8
