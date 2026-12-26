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
 * \file lplb_count_hist.cpp
 * \brief Kernel of the LplbCountHist op: one launch that atomically merges
 * 24 private per-block histograms into the caller-owned hist buffer.
 */

#include "kernel_operator.h"
#include "../../lplb_common/op_kernel/lplb_route_common.h"
#include "lplb_count_hist_tiling.h"

__aicore__ inline void LplbCountHistKernel(GM_ADDR ids_addr, GM_ADDR hist_addr,
                                               int32_t n, int32_t E) {
    constexpr int S = 24;
    const int pid = GetBlockIdx();
    const int lo = SplitAndAlign(n, pid, S, 256);
    const int hi = SplitAndAlign(n, pid + 1, S, 256);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const int32_t e_pad = (E + 31) & ~31;
    pipe.InitBuffer(buf, (kTileElements + e_pad) * 4);
    auto all = buf.Get<int32_t>();
    auto ids = all;
    auto counters = all[kTileElements];
    GlobalTensor<int32_t> in, hist;
    in.SetGlobalBuffer((__gm__ int32_t*)ids_addr);
    hist.SetGlobalBuffer((__gm__ int32_t*)hist_addr);
    Duplicate<int32_t>(counters, 0, e_pad);
    auto vs = pipe.FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
    for (int base = lo; base < hi; base += kTileElements) {
        const int len = hi - base < kTileElements ? hi - base : kTileElements;
        DataCopyExtParams extent{1, ByteSize<int32_t>(len), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(ids, in[base], extent, pad);
        auto ms = pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(ms); WaitFlag<HardEvent::MTE2_S>(ms);
        for (int j = 0; j < len; ++j) {
            int e = ids.GetValue(j);
            if (e < 0) e += E;
            if (e >= 0 && e < E) counters.SetValue(e, counters.GetValue(e) + 1);
        }
        auto next = pipe.FetchEventID(HardEvent::S_MTE2);
        SetFlag<HardEvent::S_MTE2>(next); WaitFlag<HardEvent::S_MTE2>(next);
    }
    auto ready = pipe.FetchEventID(HardEvent::S_MTE3);
    SetFlag<HardEvent::S_MTE3>(ready); WaitFlag<HardEvent::S_MTE3>(ready);
    SetAtomicAdd<int32_t>();
    DataCopyExtParams merge{1, ByteSize<int32_t>(E), 0, 0, 0};
    DataCopyPad(hist, counters, merge);
    DisableDmaAtomic();
}

extern "C" __global__ __aicore__ void lplb_count_hist(GM_ADDR ids, GM_ADDR hist,
                                                      GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LplbCountHistTilingData);
    GET_TILING_DATA(tilingData, tiling);
    LplbCountHistKernel(ids, hist, tilingData.n, tilingData.E);
}
