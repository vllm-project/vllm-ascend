/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lplb_route_common.h
 * \brief Device-side helpers shared by the LPLB routing kernels.
 */

#ifndef LPLB_ROUTE_COMMON_H
#define LPLB_ROUTE_COMMON_H

#include "kernel_operator.h"

#ifndef GM_ADDR
#define GM_ADDR void*
#endif

using namespace AscendC;

namespace {

//: Elements loaded per MTE2 tile.  2048 int32 = 8 KB of UB, well below the
//: 192 KB unified buffer of the DAV_2201 target.
constexpr int32_t kTileElements = 2048;

//! ``split_and_align`` work partitioning, integer arithmetic.
__aicore__ inline int32_t SplitAndAlign(int32_t n, int32_t par_rank, int32_t par_size,
                                        int32_t align)
{
    int32_t n_per_rank = (n + par_size - 1) / par_size;
    n_per_rank = (n_per_rank + align - 1) / align * align;
    const int64_t upper = static_cast<int64_t>(n_per_rank) * static_cast<int64_t>(par_rank);
    return upper < static_cast<int64_t>(n) ? static_cast<int32_t>(upper) : n;
}

//! Byte length of ``count`` elements of ``T`` for the DataCopyPad extent field.
template <typename T>
__aicore__ inline uint32_t ByteSize(int32_t count)
{
    return static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(T)));
}

//: Round ``count`` int32 elements up to a multiple of 32 (UB alignment).
__aicore__ inline int Aligned(int n) { return ((n + 31) / 32) * 32; }

//: Padded global -> local copy of ``n`` elements of type ``T``.
template <class T>
__aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, int n)
{
    DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, 0};
    DataCopyPad(dst, src, copy, padding);
}

//: Local -> global copy of ``n`` elements of type ``T``.
template <class T>
__aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<T> src, int n)
{
    DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, copy);
}

//: Scalar-pipe barrier for one hard event (self set + wait pair).
template <HardEvent event> __aicore__ inline void WaitPipe()
{
    auto flag = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(flag);
    WaitFlag<event>(flag);
}

constexpr int32_t kV5HashA = static_cast<int32_t>(0x9E3779B1u);  // golden-ratio odd multiplier
constexpr int32_t kV5InfBits = 0x7F800000;                        // float +INF bit pattern

}  // namespace

#endif  // LPLB_ROUTE_COMMON_H
