// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "k64_refit.h"

namespace GdnReplay::K64 {
constexpr FixpipeConfig kDenseUB = {CO2Layout::ROW_MAJOR, true};
constexpr uint32_t Panel = WINDOW * DIM;
static_assert(WINDOW == 16 && DIM == 128);

// Two vector workers share a cube, with disjoint panels in L1. Each operates
// on three V heads sharing one K panel. Both d and k are [16, 128] in request history.
__aicore__ inline LocalTensor<float> PanelL1(uint32_t sub, uint32_t which)
{
    return LocalTensor<float>(TPosition::A1, (2 * sub + which) * Panel * sizeof(float), Panel);
}

__aicore__ inline void SendPanel(LocalTensor<float> dst, LocalTensor<float> src)
{
    // FP32 NZ uses 8 floats per 32-byte block.
    for (uint32_t i = 0; i < DIM / 8; ++i) {
        DataCopy(dst[i * WINDOW * 8], src[i * 8], DataCopyParams(WINDOW, 1, DIM / 8 - 1, 0));
    }
}

__aicore__ inline void MultiplyHead(uint32_t sub, uint32_t head)
{
    auto a = LocalTensor<float>(TPosition::A2, sub * Panel * sizeof(float), Panel);
    auto b = LocalTensor<float>(TPosition::B2, sub * Panel * sizeof(float), Panel);
    auto c = LocalTensor<float>(TPosition::CO1, sub * DIM * VECTOR_BYTES, DIM * DIM);
    // L0B is private to this sub-block. Reuse its K panel for all three products.
    auto dst = LocalTensor<float>(TPosition::VECIN, head * sizeof(Matrix), DIM * DIM);
    const uint16_t flag = sub * 16;
    CrossCoreWaitFlag<0x4, PIPE_MTE1>(flag);
    LoadData2DParamsV2 ld{};
    ld.mStep = WINDOW / 16;
    ld.kStep = DIM / 8;
    ld.srcStride = WINDOW / 16;
    ld.dstStride = DIM / 16;
    ld.ifTranspose = true;
    LoadData(a, PanelL1(sub, 0), ld);
    if (head == 0) LoadData(b, PanelL1(sub, 1), ld);
    SetFlag<HardEvent::MTE1_M>(sub);
    WaitFlag<HardEvent::MTE1_M>(sub);
    MmadParams mm{};
    mm.m = DIM;
    mm.n = DIM;
    mm.k = WINDOW;
    mm.cmatrixInitVal = true;
    mm.cmatrixSource = false;
    mm.unitFlag = 0;
    Mmad(c, a, b, mm);
    SetFlag<HardEvent::M_FIX>(sub);
    WaitFlag<HardEvent::M_FIX>(sub);
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p{};
    p.nSize = DIM;
    p.mSize = DIM;
    p.srcStride = DIM;
    p.dstStride = DIM;
    p.quantPre = QuantMode_t::NoQuant;
    p.dualDstCtl = 0;
    p.subBlockId = sub != 0;
    p.isChannelSplit = false;
    p.params.ndNum = 1;
    Fixpipe<float, float, kDenseUB>(dst, c, p);
    // The AIV cannot submit this head's next panel until after this signal.
    CrossCoreSetFlag<0x4, PIPE_FIX>(static_cast<uint16_t>(flag + 1));
}

__simd_vf__ inline void WeightPanel(__ubuf__ Fit *s, uint16_t head)
{
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    auto *history = head == 2 ? &s->last : &s->matrix[2].input[head];
    Vec suffix;
    WeightHistory(history, WINDOW, suffix, m);
    StoreAlign(s->decay[head], suffix, m);
}

__simd_vf__ inline void MergePanel(__ubuf__ Fit *s, uint16_t head)
{
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    Replay<true>(s, head, WINDOW, m);
}

// One outstanding product per AIV. Head 2 returns into the scratch
// holding the inputs for heads 0 and 1. Consume both before publishing
// its panel. Only the expensive fitting passes overlap the next product.
__aicore__ inline void SubmitPanel(LocalTensor<uint8_t> ub, __ubuf__ Fit *s, uint32_t head)
{
    const uint32_t sub = GetSubBlockIdx();
    WeightPanel(s, head);
    if (head) {
        CrossCoreWaitFlag<0x4, PIPE_V>(1);
        MergePanel(s, head - 1);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    auto offset = head == 2 ? offsetof(Fit, last) : 2 * sizeof(Matrix) + head * sizeof(History);
    SendPanel(PanelL1(sub, 0), ub[offset + offsetof(History, d)].ReinterpretCast<float>());
    if (!head) SendPanel(PanelL1(sub, 1), ub[offsetof(Fit, k)].ReinterpretCast<float>());
    CrossCoreSetFlag<0x4, PIPE_MTE3>(0);
    if (head) RefitHead<true>(s, head - 1, 0);
    if (head == 2) {
        CrossCoreWaitFlag<0x4, PIPE_V>(1);
        MergePanel(s, head);
        RefitHead<true>(s, head, 0);
    }
}
} // namespace GdnReplay::K64
