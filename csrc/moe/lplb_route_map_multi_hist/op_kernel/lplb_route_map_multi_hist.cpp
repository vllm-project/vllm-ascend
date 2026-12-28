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
 * \file lplb_route_map_multi_hist.cpp
 * \brief Kernel of the LplbRouteMapMultiHist op: the v5 weighted map driven
 * directly by the histogram vector, plus the consumer-side clear.
 */

#include "kernel_operator.h"
#include "../../lplb_common/op_kernel/lplb_route_common.h"
#include "lplb_route_map_multi_hist_tiling.h"

// Consumer-side clear: every block stores zeros to its own disjoint slice of
// ``hist_zero`` (a different buffer from the histogram being read), so the
// next count launch finds it pre-zeroed without an extra Fill launch.
__aicore__ inline void RealRoutesMultiKernelV5H(GM_ADDR ids_addr, GM_ADDR hist_addr,
                                                    GM_ADDR tables_addr, GM_ADDR weights_addr,
                                                    GM_ADDR out_addr, GM_ADDR hist_zero_addr,
                                                    int32_t n, int32_t E, int32_t n_weight) {
    constexpr int S = 24;
    constexpr int VL = 256;
    const int pid = GetBlockIdx();
    const int lo = SplitAndAlign(n, pid, S, 256);
    const int hi = SplitAndAlign(n, pid + 1, S, 256);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    const int nw_pad = (n_weight + 7) & ~7;
    // 21*VL + 32: vt[0..20*VL) vectors + mask at vt[20*VL] + 32-lane zvec at vt[21*VL]
    pipe.InitBuffer(buf, (2*kTileElements + 12*E + 21*VL + nw_pad + 32)*4);
    auto all = buf.Get<int32_t>();
    auto ids = all;
    auto outv = all[kTileElements];
    auto tbl = all[2*kTileElements];
    auto fT0I = tbl[8*E];
    auto fT1I = fT0I[E];
    auto fT2I = fT1I[E];
    auto total = fT2I[E];
    auto weights = total[E].ReinterpretCast<float>();
    auto vt = all[2*kTileElements + 12*E + nw_pad];
    auto ramp  = vt;
    auto zeroV = vt[VL];
    auto oneV  = vt[2*VL];
    auto em1V  = vt[3*VL];
    auto ta    = vt[4*VL];
    auto tb    = vt[5*VL];
    auto tc    = vt[6*VL];
    auto idx4  = vt[7*VL];
    auto hf    = vt[8*VL].ReinterpretCast<float>();
    auto thr0F = vt[9*VL].ReinterpretCast<float>();
    auto thr1F = vt[10*VL].ReinterpretCast<float>();
    auto thr2F = vt[11*VL].ReinterpretCast<float>();
    auto bandF = vt[12*VL].ReinterpretCast<float>();
    auto tmpA  = vt[13*VL].ReinterpretCast<float>();
    auto tmpB  = vt[14*VL].ReinterpretCast<float>();
    auto invF  = vt[15*VL].ReinterpretCast<float>();
    auto phyF  = vt[16*VL].ReinterpretCast<float>();
    auto outF  = vt[17*VL].ReinterpretCast<float>();
    auto oneF  = vt[18*VL].ReinterpretCast<float>();
    auto zeroF = vt[19*VL].ReinterpretCast<float>();
    auto mask  = vt[20*VL].ReinterpretCast<uint8_t>();
    auto zvec  = vt[21*VL];                    // zero lanes for the tail clear
    auto fT0F = fT0I.ReinterpretCast<float>();
    auto fT1F = fT1I.ReinterpretCast<float>();
    auto fT2F = fT2I.ReinterpretCast<float>();
    GlobalTensor<int32_t> in, histg, result, placement, histz;
    GlobalTensor<float> weight_gm;
    in.SetGlobalBuffer((__gm__ int32_t*)ids_addr);
    histg.SetGlobalBuffer((__gm__ int32_t*)hist_addr);
    placement.SetGlobalBuffer((__gm__ int32_t*)tables_addr);
    result.SetGlobalBuffer((__gm__ int32_t*)out_addr);
    histz.SetGlobalBuffer((__gm__ int32_t*)hist_zero_addr);
    weight_gm.SetGlobalBuffer((__gm__ float*)weights_addr);
    DataCopy(tbl, placement, 8*E);
    DataCopy(weights, weight_gm, nw_pad);
    DataCopy(total, histg, E);
    auto ms=pipe.FetchEventID(HardEvent::MTE2_S);
    SetFlag<HardEvent::MTE2_S>(ms); WaitFlag<HardEvent::MTE2_S>(ms);
    // Population gate on the (possibly post-all-reduce) histogram: local>0
    // implies hist>0, and hist>0 with local==0 selects a band no local lane
    // ever gathers.
    for(int e=0;e<E;++e) {
        const int32_t population = total.GetValue(e);
        const int32_t k = tbl.GetValue(e+7*E);
        const bool live = k>=2 && k<=4 && population>0;
        float cum = 0.0f;
        if (live) {
            cum += weights.GetValue(tbl.GetValue(e+4*E));
            fT0F.SetValue(e, cum*4294967296.0f - 2147483648.0f);
        } else {
            fT0I.SetValue(e, kV5InfBits);
        }
        if (live && k>2) {
            cum += weights.GetValue(tbl.GetValue(e+5*E));
            fT1F.SetValue(e, cum*4294967296.0f - 2147483648.0f);
        } else {
            fT1I.SetValue(e, kV5InfBits);
        }
        if (live && k>3) {
            cum += weights.GetValue(tbl.GetValue(e+6*E));
            fT2F.SetValue(e, cum*4294967296.0f - 2147483648.0f);
        } else {
            fT2I.SetValue(e, kV5InfBits);
        }
    }
    Duplicate<int32_t>(zeroV,0,VL);
    Duplicate<int32_t>(oneV,1,VL);
    Duplicate<int32_t>(em1V,E-1,VL);
    for(int i=0;i<VL;++i) ramp.SetValue(i,i);
    Duplicate<float>(oneF,1.0f,VL);
    Duplicate<float>(zeroF,0.0f,VL);
    // The scalar-pipe writes above (fT0I/fT1I/fT2I thresholds, ramp) are
    // consumed by the vector pipe (Gather/Adds) inside the tile loop: publish
    // them across the S->V pipe boundary before the first chunk reads them.
    auto s2v=pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
    for(int base=lo;base<hi;base+=kTileElements) {
        int len=hi-base < kTileElements ? hi-base:kTileElements;
        DataCopyExtParams extent{1,ByteSize<int32_t>(len),0,0,0};
        DataCopyPadExtParams<int32_t> pad{false,0,0,0};
        DataCopyPad(ids,in[base],extent,pad);
        auto m2v=pipe.FetchEventID(HardEvent::MTE2_V);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        const int chunks=(len+VL-1)/VL;
        for(int c=0;c<chunks;++c) {
            auto idc = ids[c*VL];
            Sub<int32_t>(ta,zeroV,idc,VL);
            Max<int32_t>(ta,ta,zeroV,VL);
            Min<int32_t>(tb,ta,oneV,VL);
            Muls<int32_t>(ta,tb,E,VL);
            Add<int32_t>(idc,idc,ta,VL);
            Sub<int32_t>(ta,zeroV,idc,VL);
            Max<int32_t>(ta,ta,zeroV,VL);
            Min<int32_t>(ta,ta,oneV,VL);
            Sub<int32_t>(tb,idc,em1V,VL);
            Max<int32_t>(tb,tb,zeroV,VL);
            Min<int32_t>(tb,tb,oneV,VL);
            Add<int32_t>(tc,ta,tb,VL);
            Max<int32_t>(ta,idc,zeroV,VL);
            Min<int32_t>(ta,ta,em1V,VL);
            // Gather srcOffset values are BYTE offsets (the A3 api2 impl
            // shifts them right by 2 to index B32 elements), so the row-major
            // [8,E] table offsets stay scaled by sizeof(int32).
            Muls<int32_t>(ta,ta,4,VL);
            Adds<int32_t>(tb,ramp,base+c*VL,VL);
            Muls<int32_t>(tb,tb,kV5HashA,VL);
            Cast<float,int32_t>(hf,tb,RoundMode::CAST_RINT,VL);
            auto u32a = ta.ReinterpretCast<uint32_t>();
            Gather<float>(thr0F,fT0F,u32a,0,VL);
            Gather<float>(thr1F,fT1F,u32a,0,VL);
            Gather<float>(thr2F,fT2F,u32a,0,VL);
            PipeBarrier<PIPE_V>();
            Compare(mask,hf,thr0F,CMPMODE::GE,VL);
            Select(bandF,mask,oneF,zeroF,SELMODE::VSEL_TENSOR_TENSOR_MODE,VL);
            Compare(mask,hf,thr1F,CMPMODE::GE,VL);
            Select(tmpA,mask,oneF,zeroF,SELMODE::VSEL_TENSOR_TENSOR_MODE,VL);
            Add<float>(bandF,bandF,tmpA,VL);
            Compare(mask,hf,thr2F,CMPMODE::GE,VL);
            Select(tmpA,mask,oneF,zeroF,SELMODE::VSEL_TENSOR_TENSOR_MODE,VL);
            Add<float>(bandF,bandF,tmpA,VL);
            Cast<float,int32_t>(tmpA,ta,RoundMode::CAST_RINT,VL);
            Muls<float>(tmpB,bandF,(float)(4*E),VL);
            Add<float>(tmpA,tmpA,tmpB,VL);
            Cast<int32_t,float>(idx4,tmpA,RoundMode::CAST_RINT,VL);
            auto u32b = idx4.ReinterpretCast<uint32_t>();
            Gather<int32_t>(tb,tbl,u32b,0,VL);
            PipeBarrier<PIPE_V>();
            Cast<float,int32_t>(phyF,tb,RoundMode::CAST_RINT,VL);
            Cast<float,int32_t>(invF,tc,RoundMode::CAST_RINT,VL);
            Adds<float>(tmpA,phyF,1.0f,VL);
            Mul<float>(tmpA,invF,tmpA,VL);
            Sub<float>(outF,phyF,tmpA,VL);
            Cast<int32_t,float>(outv[c*VL],outF,RoundMode::CAST_RINT,VL);
        }
        auto vm3=pipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(vm3); WaitFlag<HardEvent::V_MTE3>(vm3);
        DataCopyPad(result[base],outv,extent);
        auto m3s=pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
        auto vm2=pipe.FetchEventID(HardEvent::V_MTE2);
        SetFlag<HardEvent::V_MTE2>(vm2); WaitFlag<HardEvent::V_MTE2>(vm2);
    }
    // ---- consumer-side clear: block-disjoint zero slice of hist_zero ----
    Duplicate<int32_t>(zvec, 0, 32);
    auto sv=pipe.FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(sv); WaitFlag<HardEvent::V_S>(sv);
    auto st=pipe.FetchEventID(HardEvent::S_MTE3);
    SetFlag<HardEvent::S_MTE3>(st); WaitFlag<HardEvent::S_MTE3>(st);
    const int zl = (E + S - 1) / S;
    const int z0 = pid * zl;
    if (z0 < E) {
        const int zn = z0 + zl <= E ? zl : E - z0;
        DataCopyExtParams zext{1,ByteSize<int32_t>(zn),0,0,0};
        DataCopyPad(histz[z0], zvec, zext);
    }
}

// The launcher passes GM buffers in the op-def order: the five inputs
// (ids, hist, table, weights, histZero) and then the output (out). The old
// entry point declared out before histZero, so the routed ids were stored
// into hist_zero and the consumer-side clear zeroed the first E elements of
// out instead — keep these two in def order.
extern "C" __global__ __aicore__ void lplb_route_map_multi_hist(GM_ADDR ids, GM_ADDR hist,
                                                                GM_ADDR table, GM_ADDR weights,
                                                                GM_ADDR histZero, GM_ADDR out,
                                                                GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LplbRouteMapMultiHistTilingData);
    GET_TILING_DATA(tilingData, tiling);
    RealRoutesMultiKernelV5H(ids, hist, table, weights, out, histZero, tilingData.n,
                             tilingData.E, tilingData.nw);
}
