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
 * \file lplb_relief_solve_multi.cpp
 * \brief Kernel of the LplbReliefSolveMulti op: the multi-replica Relief
 * solve (arXiv 2611.11402).  Plan words: replica_start[E+1] | replica_rank[T]
 * | replica_slot[T] | move_a[M] | move_b[M] with K in [1, 4] replicas per
 * expert; loads start at the uniform share (h[e] << 20) / K_e so
 * sum(mass) == tok holds by construction, then moves run serially in expert
 * order on one scalar-pipe core (all state UB-resident, schedule-independent
 * results).  Loads/masses are int64 scaled tokens, counts int32, and
 * ``avail`` gets an atomic flag add (1 = plan valid).  UB capacities come
 * from the ``max_*`` op attrs; the active geometry [entries, moves, nw, g]
 * is read from ``meta`` (int32[4]) each launch.
 */

#include "kernel_operator.h"
#include "../../lplb_common/op_kernel/lplb_route_common.h"
#include "lplb_relief_solve_multi_tiling.h"

__aicore__ inline void LplbReliefMultiKernel(GM_ADDR hist_addr, GM_ADDR plan_addr,
                                                 GM_ADDR meta_addr, GM_ADDR avail_addr,
                                                 GM_ADDR ow_addr, int max_g, int experts,
                                                 int max_entries, int max_moves, int max_nw,
                                                 int passes)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> meta_buf, hist_buf, plan_buf, load_buf, mass_buf, owner_buf, ow_buf,
        flag_buf;
    pipe.InitBuffer(meta_buf, 32);
    pipe.InitBuffer(hist_buf, Aligned(experts * 4));
    pipe.InitBuffer(plan_buf, Aligned((experts + 1 + 2 * max_entries + 2 * max_moves) * 4));
    pipe.InitBuffer(load_buf, Aligned(max_g * 8));
    pipe.InitBuffer(mass_buf, Aligned((max_entries + 1) * 8));
    pipe.InitBuffer(owner_buf, Aligned((max_entries + 1) * 4));
    pipe.InitBuffer(ow_buf, Aligned((max_nw + 1) * 4));
    pipe.InitBuffer(flag_buf, 32);
    auto meta = meta_buf.Get<int32_t>();
    auto h = hist_buf.Get<int32_t>();
    auto plan = plan_buf.Get<int32_t>();
    auto loads = load_buf.Get<int64_t>();
    auto masses = mass_buf.Get<int64_t>();
    auto owner = owner_buf.Get<int32_t>();
    auto weights = ow_buf.Get<float>();
    auto flag = flag_buf.Get<int32_t>();
    GlobalTensor<int32_t> mg, hg, pg, ag;
    GlobalTensor<float> wg;
    mg.SetGlobalBuffer((__gm__ int32_t*)meta_addr);
    hg.SetGlobalBuffer((__gm__ int32_t*)hist_addr);
    pg.SetGlobalBuffer((__gm__ int32_t*)plan_addr);
    ag.SetGlobalBuffer((__gm__ int32_t*)avail_addr);
    wg.SetGlobalBuffer((__gm__ float*)ow_addr);
    Load(h, hg, experts);
    Load(meta, mg, 4);
    WaitPipe<HardEvent::MTE2_S>();
    const int entries = meta.GetValue(0);
    const int moves = meta.GetValue(1);
    const int nw = meta.GetValue(2);
    const int g = meta.GetValue(3);
    const bool meta_ok = (entries >= experts && entries <= max_entries && moves >= 0 &&
                          moves <= max_moves && nw >= 0 && nw <= max_nw && g >= 1 && g <= max_g);
    bool valid = meta_ok;
    if (meta_ok) {
        const int words = experts + 1 + 2 * entries + 2 * moves;
        Load(plan, pg, words);
        WaitPipe<HardEvent::MTE2_S>();
        for (int r = 0; r < g; ++r) loads.SetValue(r, 0);
        for (int k = 0; k < nw; ++k) weights.SetValue(k, 0.5f);
        for (int e = 0; e < experts; ++e) {
            const int s0 = plan.GetValue(e), s1 = plan.GetValue(e + 1);
            const int count = h.GetValue(e);
            if (count < 0 || s0 >= s1 || s1 > entries || (s1 - s0) > 4) {
                valid = false;
                continue;
            }
            const int64_t share = (static_cast<int64_t>(count) << 20) / (s1 - s0);
            for (int j = s0; j < s1; ++j) {
                const int rank = plan.GetValue(experts + 1 + j);
                const int slot = plan.GetValue(experts + 1 + entries + j);
                owner.SetValue(j, e);
                masses.SetValue(j, share);
                if (rank < 0 || rank >= g || slot < -1 || slot >= nw) {
                    valid = false;
                    continue;
                }
                loads.SetValue(rank, loads.GetValue(rank) + share);
            }
        }
        if (valid) {
            const int move_base = experts + 1 + 2 * entries;
            for (int p = 0; p < passes; ++p) {
                for (int m = 0; m < moves; ++m) {
                    const int a = plan.GetValue(move_base + m);
                    const int b = plan.GetValue(move_base + moves + m);
                    if (a < 0 || a >= entries || b < 0 || b >= entries || a == b) continue;
                    const int ra = plan.GetValue(experts + 1 + a);
                    const int rb = plan.GetValue(experts + 1 + b);
                    const int64_t gap = loads.GetValue(ra) - loads.GetValue(rb);
                    if (gap == 0) continue;
                    const int sender = gap > 0 ? a : b, receiver = gap > 0 ? b : a;
                    const int64_t half = (gap > 0 ? gap : -gap) >> 1;
                    const int64_t mass = masses.GetValue(sender);
                    const int64_t amount = half < mass ? half : mass;
                    if (amount > 1) {
                        const int rs = plan.GetValue(experts + 1 + sender);
                        const int rr = plan.GetValue(experts + 1 + receiver);
                        loads.SetValue(rs, loads.GetValue(rs) - amount);
                        loads.SetValue(rr, loads.GetValue(rr) + amount);
                        masses.SetValue(sender, mass - amount);
                        masses.SetValue(receiver, masses.GetValue(receiver) + amount);
                    }
                }
            }
            for (int j = 0; j < entries; ++j) {
                const int slot = plan.GetValue(experts + 1 + entries + j);
                if (slot >= 0) {
                    const int64_t tok = static_cast<int64_t>(h.GetValue(owner.GetValue(j))) << 20;
                    if (tok > 0)
                        weights.SetValue(slot, static_cast<float>(masses.GetValue(j)) /
                                                   static_cast<float>(tok));
                }
            }
        }
    }
    flag.SetValue(0, valid ? 1 : 0);
    WaitPipe<HardEvent::S_MTE3>();
    if (meta_ok && nw > 0) Store(wg, weights, nw);
    SetAtomicAdd<int32_t>();
    Store(ag, flag, 1);
    DisableDmaAtomic();
}

extern "C" __global__ __aicore__ void lplb_relief_solve_multi(GM_ADDR hist, GM_ADDR plan,
                                                              GM_ADDR meta, GM_ADDR weights,
                                                              GM_ADDR avail, GM_ADDR workspace,
                                                              GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LplbReliefSolveMultiTilingData);
    GET_TILING_DATA(tilingData, tiling);
    LplbReliefMultiKernel(hist, plan, meta, avail, weights, tilingData.g, tilingData.E,
                          tilingData.entries, tilingData.moves, tilingData.nw,
                          tilingData.passes);
}
